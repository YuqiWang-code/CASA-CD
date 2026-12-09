function out = train_layers(Z, T, Tclean, mode, opts)
% 共享训练框架：切空间仿射族上的动量 SGD，损失 = 洛伦兹距离平方均值
%   Z     : n x M 切空间输入
%   T     : (n+1) x M 流形目标（含噪）
%   Tclean: (n+1) x M 无噪目标（可空；非空时计算测试损失）
%   mode  : 'single' | 'single_bn' | 'multi' | 'multi_bn'
%         | 'multi_bn_fix' | 'multi_bn_mu' | 'repopt' | 'repopt_mu'
%   opts  : lr, mom, iters, chk(检查点), c, alpha(3x1 分支权重),
%           gamma_branch(n x 3, 固定尺度 g1,g2,g3, 用于 fix/mu/repopt 系列),
%           G(n x 1, repopt 的逐通道 multiplier), gd_every(梯度多样性采样间隔)
% 输出 out: Lchk(训练损失), Tchk(测试损失), Wbar/bbar(多分支折叠后),
%           Tchk_dep(折叠部署的测试损失), gd(梯度多样性), info(参数量/MAC), Wtraj(可选)
rng(opts.seed);
n = size(Z,1); M = size(Z,2); c = opts.c;
al = opts.alpha(:);
mom = opts.mom; lr = opts.lr; iters = opts.iters; chk = opts.chk;
hasT = ~isempty(Tclean);

% ---------- 初始化 ----------
sc = 0.3/sqrt(n);
if opts.seed==0, rng(1); else, rng(opts.seed); end
switch mode
    case {'single','single_bn'}
        W = sc*randn(n); b = 0.2*randn(n,1);
        mW = zeros(n); mb = zeros(n,1);
        if strcmp(mode,'single_bn')
            gam = 0.5+0.5*rand(n,1); bet = 0.1*randn(n,1);
            mg = zeros(n,1); mbe = zeros(n,1);
        end
    case {'multi','multi_bn','multi_bn_fix','multi_bn_mu'}
        % 折叠后初始 ≈ single 初始: al1*Wf + al2*diag(wd) + al3*g3*I
        Wf = sc*randn(n);            bf = 0.2*randn(n,1)/al(1);
        wd = 0.02*randn(n,1);        bd = 0.02*randn(n,1)/al(2);
        mWf = zeros(n);  mbf = zeros(n,1);  mwd = zeros(n,1);  mbd = zeros(n,1);
        if strcmp(mode,'multi')
            g = ones(n,3); be = zeros(n,3);
        elseif strcmp(mode,'multi_bn')
            g = 0.5+0.5*rand(n,3); be = 0.1*randn(n,3);
            mg = zeros(n,3); mbe = zeros(n,3);
        elseif strcmp(mode,'multi_bn_fix')
            g = opts.gamma_branch; be = zeros(n,3);   % g 固定, 无 mu/sg
        else % multi_bn_mu
            g = opts.gamma_branch; be = 0.05*randn(n,3);  % g 固定, batch mu, be 可学
            mbe = zeros(n,3);
        end
    case {'repopt','repopt_mu'}
        % Rule of Init：初始 = 多分支折叠初始，且与 multi 系列同一随机流
        rng(opts.seed);
        Wf0 = sc*randn(n);    bf0 = 0.2*randn(n,1);
        wd0 = 0.02*randn(n,1); bd0 = 0.02*randn(n,1);
        g = opts.gamma_branch;
        W = al(1)*g(:,1).*Wf0 + al(2)*diag(g(:,2).*wd0) + al(3)*diag(g(:,3));
        if strcmp(mode,'repopt')
            b = al(1)*g(:,1).*bf0 + al(2)*g(:,2).*bd0;
        else % repopt_mu: 折叠 bias = Σal_i*be_i0
            be0 = 0.05*randn(n,3);
            b = al(1)*be0(:,1) + al(2)*be0(:,2) + al(3)*be0(:,3);
        end
        mW = zeros(n); mb = zeros(n,1);
        G = opts.G; gbm = opts.gb;
    otherwise, error('unknown mode %s', mode);
end

zbar = mean(Z,2);
Lchk = zeros(1,numel(chk)); Tchk = zeros(1,numel(chk)); ci = 1;
gd = [];
Wtraj = zeros(n,n,iters);

for it = 1:iters
    % ---------- 前向 ----------
    switch mode
        case 'single'
            v = W*Z + b;
        case 'single_bn'
            u = W*Z + b; [v,mu,sg] = bn_fwd(u,gam,bet);
        case 'multi'
            v = al(1)*(Wf*Z+bf) + al(2)*(wd.*Z+bd) + al(3)*Z;
        case 'multi_bn'
            [u1,mu1,sg1] = bn_fwd(Wf*Z+bf, g(:,1), be(:,1));
            [u2,mu2,sg2] = bn_fwd(wd.*Z+bd, g(:,2), be(:,2));
            [u3,mu3,sg3] = bn_fwd(Z, g(:,3), be(:,3));
            v = al(1)*u1 + al(2)*u2 + al(3)*u3;
        case 'multi_bn_fix'
            u1 = g(:,1).*(Wf*Z+bf); u2 = g(:,2).*(wd.*Z+bd); u3 = g(:,3).*Z;
            v = al(1)*u1 + al(2)*u2 + al(3)*u3;
        case 'multi_bn_mu'
            mu1 = mean(Wf*Z+bf,2); u1 = g(:,1).*(Wf*Z+bf-mu1) + be(:,1);
            mu2 = mean(wd.*Z+bd,2); u2 = g(:,2).*(wd.*Z+bd-mu2) + be(:,2);
            mu3 = mean(Z,2);         u3 = g(:,3).*(Z-mu3) + be(:,3);
            v = al(1)*u1 + al(2)*u2 + al(3)*u3;
        case 'repopt'
            v = W*Z + b;
        case 'repopt_mu'
            v = W*(Z - zbar) + b;
    end
    y = exp_lorentz(v, c);
    [L, grd] = loss_grad(y, T, v, c);   % grd: n x M 损失梯度（与分支尺度 g 严格区分）

    % ---------- 反向 + 更新 ----------
    switch mode
        case 'single'
            gW = grd*Z'/M; gb = mean(grd,2);
            mW = mom*mW + gW; mb = mom*mb + gb;
            W = W - lr*mW; b = b - lr*mb;
        case 'single_bn'
            [du, gg, gbe] = bn_bwd(grd, u, mu, sg, gam);
            gW = du*Z'/M; gb = mean(du,2);
            mW = mom*mW + gW; mb = mom*mb + gb;
            mg = mom*mg + gg; mbe = mom*mbe + gbe;
            W = W - lr*mW; b = b - lr*mb; gam = gam - lr*mg; bet = bet - lr*mbe;
        case 'multi'
            gh1 = al(1)*grd; gh2 = al(2)*grd; gh3 = al(3)*grd;
            gWf = gh1*Z'/M; gbf = mean(gh1,2);
            gwd = sum(gh2.*Z,2)/M; gbd = mean(gh2,2);
            mWf = mom*mWf + gWf; mbf = mom*mbf + gbf;
            mwd = mom*mwd + gwd; mbd = mom*mbd + gbd;
            Wf = Wf - lr*mWf; bf = bf - lr*mbf; wd = wd - lr*mwd; bd = bd - lr*mbd;
        case 'multi_bn'
            gh1 = al(1)*grd; gh2 = al(2)*grd; gh3 = al(3)*grd;
            [du1,gg1,gbe1] = bn_bwd(gh1, Wf*Z+bf, mu1, sg1, g(:,1));
            [du2,gg2,gbe2] = bn_bwd(gh2, wd.*Z+bd, mu2, sg2, g(:,2));
            [du3,gg3,gbe3] = bn_bwd(gh3, Z, mu3, sg3, g(:,3));
            gWf = du1*Z'/M; gbf = mean(du1,2);
            gwd = sum(du2.*Z,2)/M; gbd = mean(du2,2);
            mWf = mom*mWf + gWf; mbf = mom*mbf + gbf;
            mwd = mom*mwd + gwd; mbd = mom*mbd + gbd;
            mg = mom*mg + [gg1 gg2 gg3]; mbe = mom*mbe + [gbe1 gbe2 gbe3];
            Wf = Wf - lr*mWf; bf = bf - lr*mbf; wd = wd - lr*mwd; bd = bd - lr*mbd;
            g = g - lr*mg; be = be - lr*mbe;
        case 'multi_bn_fix'
            % 折叠后等效更新：ΔW̄ = -lr*G.*(grd*Z'/M)，G = Σ al_i^2 g_i^2
            gWf = al(1)*g(:,1).*(grd*Z'/M);  gbf = al(1)*g(:,1).*mean(grd,2);
            gwd = al(2)*g(:,2).*(sum(grd.*Z,2)/M); gbd = al(2)*g(:,2).*mean(grd,2);
            mWf = mom*mWf + gWf; mbf = mom*mbf + gbf;
            mwd = mom*mwd + gwd; mbd = mom*mbd + gbd;
            Wf = Wf - lr*mWf; bf = bf - lr*mbf; wd = wd - lr*mwd; bd = bd - lr*mbd;
        case 'multi_bn_mu'
            % 分支内 batch 均值抵消，bias 梯度为 0；等效更新 ΔW̄ = -lr*G.*(grd*Z'/M - ḡ*z̄')
            gWf = al(1)*g(:,1).*(grd*Z'/M - mean(grd,2)*zbar'); gbf = 0;
            gwd = al(2)*g(:,2).*(sum(grd.*Z,2)/M - mean(grd,2).*zbar); gbd = 0;
            gbe1 = al(1)*mean(grd,2); gbe2 = al(2)*mean(grd,2); gbe3 = al(3)*mean(grd,2);
            mWf = mom*mWf + gWf; mbf = mom*mbf + gbf;
            mwd = mom*mwd + gwd; mbd = mom*mbd + gbd;
            mbe = mom*mbe + [gbe1 gbe2 gbe3];
            Wf = Wf - lr*mWf; bf = bf - lr*mbf; wd = wd - lr*mwd; bd = bd - lr*mbd;
            be = be - lr*mbe;
        case 'repopt'
            gW = grd*Z'/M; gb = mean(grd,2);
            mW = mom*mW + G.*gW; mb = mom*mb + G.*gb;
            W = W - lr*mW; b = b - lr*mb;
        case 'repopt_mu'
            gW = grd*Z'/M - mean(grd,2)*zbar';
            gb = mean(grd,2);
            mW = mom*mW + G.*gW; mb = mom*mb + gbm.*gb;
            W = W - lr*mW; b = b - lr*mb;
    end

    % ---------- 梯度多样性（multi_bn 系） ----------
    if ~isempty(opts.gd_every) && mod(it, opts.gd_every)==0 && any(strcmp(mode,{'multi','multi_bn'}))
        if strcmp(mode,'multi')
            a1 = al(1)*(grd*Z'/M); a2 = al(2)*sum(grd.*Z,2)/M;
        else
            a1 = du1*Z'/M; a2 = sum(du2.*Z,2)/M;
        end
        cs = (diag(a1)'*a2) / max(norm(diag(a1))*norm(a2), 1e-30);
        gd(end+1,:) = [it, cs]; %#ok<AGROW>
    end

    % ---------- 检查点 ----------
    if any(strcmp(mode,{'multi','multi_bn','multi_bn_fix','multi_bn_mu'}))
        Wtr = fold_multi(Wf,bf,wd,bd,g,be,mode,n,al,Z);
        Wtraj(:,:,it) = Wtr;
    else
        Wtraj(:,:,it) = W;
    end
    if ci <= numel(chk) && it == chk(ci)
        Lchk(ci) = L;
        if hasT
            yc = exp_lorentz(v, c);
            Tchk(ci) = mean((acosh(max(-c.*(-Tclean(1,:).*yc(1,:) + sum(Tclean(2:end,:).*yc(2:end,:),1)),1+1e-14))/sqrt(c)).^2);
        end
        ci = ci + 1;
    end
end

% ---------- 折叠输出 ----------
if any(strcmp(mode,{'multi','multi_bn','multi_bn_fix','multi_bn_mu'}))
    [Wbar, bbar] = fold_multi_final(Wf,bf,wd,bd,g,be,mode,n,al,Z);
else
    Wbar = W; bbar = b;
end
if strcmp(mode,'single_bn')
    u = W*Z + b; [~,mu,sg] = bn_fwd(u,gam,bet);
    Wbar = (gam./sg).*W; bbar = (gam./sg).*(b-mu) + bet;
end
out.Lchk = Lchk; out.Tchk = Tchk; out.Wbar = Wbar; out.bbar = bbar; out.gd = gd;
out.info.np = train_params(mode, n);
out.br = [];
if any(strcmp(mode,{'multi','multi_bn','multi_bn_fix','multi_bn_mu'}))
    out.br = struct('Wf',Wf,'bf',bf,'wd',wd,'bd',bd,'g',g,'be',be);
end
if hasT
    if any(strcmp(mode,{'multi_bn_mu','repopt_mu'}))
        yd = exp_lorentz(Wbar*(Z - zbar) + bbar, c);
    else
        yd = exp_lorentz(Wbar*Z + bbar, c);
    end
    out.Tchk_dep = mean((acosh(max(-c.*(-Tclean(1,:).*yd(1,:) + sum(Tclean(2:end,:).*yd(2:end,:),1)),1+1e-14))/sqrt(c)).^2);
end
out.Wtraj = Wtraj;
end

% ================= 子函数 =================

function [uh, mu, sg] = bn_fwd(u, gam, bet)
mu = mean(u,2); sg = std(u,0,2);
uh = gam.*(u-mu)./sg + bet;
end

function [du, gg, gbe] = bn_bwd(gh, u, mu, sg, gam)
% 含 batch mu/sg 全路径的标准 BN 反向
M2 = size(u,2);
xhat = (u-mu)./sg;
du = (gam./sg).*(gh - mean(gh,2) - xhat.*mean(gh.*xhat,2));
gg = sum(gh.*xhat,2)/M2; gbe = mean(gh,2);
end

function [L, gv] = loss_grad(y, T, v, c)
% L = mean d^2(y,T); gv = dL/dv
al = -c.*(-T(1,:).*y(1,:) + sum(T(2:end,:).*y(2:end,:),1));
al = max(al, 1+1e-14);
gy = 2.*acosh(al)./sqrt(al.^2-1).*[T(1,:); -T(2:end,:)];
r = vecnorm(v,2,1); a = sqrt(c).*r;
tiny = a < 1e-12;
sa = sinh(a)./a; sa(tiny) = 1;
s2 = (a.*cosh(a)-sinh(a))./a.^2; s2(tiny) = 0;
gv = (sinh(a)./r).*gy(1,:).*v + sa.*gy(2:end,:) + (sqrt(c)./r).*s2.*sum(gy(2:end,:).*v,1).*v;
L = mean((acosh(al)./sqrt(c)).^2);
end

function Wfld = fold_multi(Wf,bf,wd,bd,g,be,mode,n,al,Z)
% 训练中实时折叠（轨迹记录用）
if strcmp(mode,'multi')
    Wfld = al(1)*Wf + al(2)*diag(wd) + al(3)*eye(n);
elseif strcmp(mode,'multi_bn')
    sg1 = std(Wf*Z+bf,0,2); sg2 = std(wd.*Z+bd,0,2); sg3 = std(Z,0,2);
    Wfld = al(1)*(g(:,1)./sg1).*Wf + al(2)*diag((g(:,2)./sg2).*wd) + al(3)*diag(g(:,3)./sg3);
elseif strcmp(mode,'multi_bn_fix')
    Wfld = al(1)*g(:,1).*Wf + al(2)*diag(g(:,2).*wd) + al(3)*diag(g(:,3));
else % multi_bn_mu
    Wfld = al(1)*g(:,1).*Wf + al(2)*diag(g(:,2).*wd) + al(3)*diag(g(:,3));
end
end

function [Wbar, bbar] = fold_multi_final(Wf,bf,wd,bd,g,be,mode,n,al,Z)
if strcmp(mode,'multi')
    Wbar = al(1)*Wf + al(2)*diag(wd) + al(3)*eye(n);
    bbar = al(1)*bf + al(2)*bd;
elseif strcmp(mode,'multi_bn')
    sg1 = std(Wf*Z+bf,0,2); sg2 = std(wd.*Z+bd,0,2); sg3 = std(Z,0,2);
    mu1 = mean(Wf*Z+bf,2); mu2 = mean(wd.*Z+bd,2); mu3 = mean(Z,2);
    Wbar = al(1)*(g(:,1)./sg1).*Wf + al(2)*diag((g(:,2)./sg2).*wd) + al(3)*diag(g(:,3)./sg3);
    bbar = al(1)*((g(:,1)./sg1).*(bf-mu1)+be(:,1)) + al(2)*((g(:,2)./sg2).*(bd-mu2)+be(:,2)) + al(3)*((g(:,3)./sg3).*(0-mu3)+be(:,3));
elseif strcmp(mode,'multi_bn_fix')
    Wbar = al(1)*g(:,1).*Wf + al(2)*diag(g(:,2).*wd) + al(3)*diag(g(:,3));
    bbar = al(1)*g(:,1).*bf + al(2)*g(:,2).*bd;
else % multi_bn_mu
    Wbar = al(1)*g(:,1).*Wf + al(2)*diag(g(:,2).*wd) + al(3)*diag(g(:,3));
    bbar = al(1)*be(:,1) + al(2)*be(:,2) + al(3)*be(:,3);
end
end

function np = train_params(mode, n)
switch mode
    case 'single',         np = n*n + n;
    case 'single_bn',      np = n*n + n + 2*n;
    case 'multi',          np = n*n + n + n + n;
    case 'multi_bn',       np = n*n + n + n + n + 3*2*n;
    case 'multi_bn_fix',   np = n*n + n + n + n;
    case 'multi_bn_mu',    np = n*n + n + n + n + 3*n;
    case {'repopt','repopt_mu'}, np = n*n + n;
end
end


