%% run_speed2.m —— 任务1 补充2：mini-batch 下的 lr 预扫与最优 lr 公平对比
clear; clc;
BASE = fileparts(mfilename('fullpath')); ROOT = fileparts(BASE);
addpath(genpath(ROOT));
rng(1);
n = 8; M = 64; c = 1; noise = 0.3;
kappas = [1 10 100 1000];
Wstar = cell(4,1);
Z = randn(n,M);
for ki = 1:4
    U = orth(randn(n)); s = 10.^linspace(0,-log10(kappas(ki)),n)';
    Wstar{ki} = U*diag(s)*U';
end
bstar = 0.3*randn(n,1);
Tclean = cell(4,1); T = cell(4,1);
for ki = 1:4
    Tclean{ki} = exp_lorentz(Wstar{ki}*Z + bstar, c);
    T{ki} = exp_lorentz(Wstar{ki}*Z + bstar + noise*randn(n,M), c);
end
al = [1; 0.5; 0.5]; mom = 0.9;
fid = fopen(fullfile(ROOT,'results','speed_summary.txt'),'a');
both(fid,'\n== mini-batch lr 预扫 (mb=16, seed1, 3000 iters) ==\n');
bestlr = containers.Map();
for cfg = {'single','multi_bn'}
    bestv = inf; bestl = 0;
    for lr = [0.005 0.01 0.02 0.05 0.1]
        o = train_minibatch(Z, T{3}, Tclean{3}, cfg{1}, lr, 16, 1, 3000, 100, al, c, mom);
        both(fid,'  %-9s lr=%.3f -> Tf %.4e\n', cfg{1}, lr, o);
        if o < bestv, bestv = o; bestl = lr; end
    end
    bestlr(cfg{1}) = bestl;
    both(fid,'  %-9s best lr=%.3f\n', cfg{1}, bestl);
end
both(fid,'\n== mini-batch 最优 lr 公平对比 (mb=16, 5 seeds) ==\n');
for cfg = {'single','multi_bn'}
    Tf = zeros(1,5);
    for si = 1:5
        o = train_minibatch(Z, T{3}, Tclean{3}, cfg{1}, bestlr(cfg{1}), 16, si, 3000, 100, al, c, mom);
        Tf(si) = o;
    end
    both(fid,'  %-9s lr=%.3f 最终测试损失 %.4e +- %.4e\n', cfg{1}, bestlr(cfg{1}), mean(Tf), std(Tf));
end
fclose(fid);
both(1,'== mini-batch 预扫完成，见 results/speed_summary.txt ==\n');

function Tf = train_minibatch(Z, T, Tclean, mode, lr, mb, seed, iters, chk, al, c, mom) %#ok<INUSD>
rng(seed);
n = size(Z,1); M = size(Z,2);
sc = 0.3/sqrt(n);
W = sc*randn(n); b = 0.2*randn(n,1); mW = zeros(n); mbv = zeros(n,1);
if strcmp(mode,'multi_bn')
    Wf = sc*randn(n); bf = 0.2*randn(n,1)/al(1);
    wd = 0.02*randn(n,1); bd = 0.02*randn(n,1)/al(2);
    g = 0.5+0.5*rand(n,3); be = 0.1*randn(n,3);
    mWf = zeros(n); mbf = zeros(n,1); mwd = zeros(n,1); mbd = zeros(n,1);
    mg = zeros(n,3); mbe = zeros(n,3);
end
for it = 1:iters
    idx = randperm(M, mb);
    Zb = Z(:,idx); Tb = T(:,idx);
    if strcmp(mode,'single')
        v = W*Zb + b;
    else
        [u1,mu1,sg1] = bn_fwd_l(Wf*Zb+bf, g(:,1), be(:,1));
        [u2,mu2,sg2] = bn_fwd_l(wd.*Zb+bd, g(:,2), be(:,2));
        [u3,mu3,sg3] = bn_fwd_l(Zb, g(:,3), be(:,3));
        v = al(1)*u1 + al(2)*u2 + al(3)*u3;
    end
    y = exp_lorentz(v, c);
    alj = max(-c.*(-Tb(1,:).*y(1,:) + sum(Tb(2:end,:).*y(2:end,:),1)), 1+1e-14);
    gy = 2.*acosh(alj)./sqrt(alj.^2-1).*[Tb(1,:); -Tb(2:end,:)];
    r = vecnorm(v,2,1); a = sqrt(c).*r;
    tiny = a < 1e-12;
    sa = sinh(a)./a; sa(tiny) = 1;
    s2 = (a.*cosh(a)-sinh(a))./a.^2; s2(tiny) = 0;
    grd = (sinh(a)./r).*gy(1,:).*v + sa.*gy(2:end,:) + (sqrt(c)./r).*s2.*sum(gy(2:end,:).*v,1).*v;
    if strcmp(mode,'single')
        gW = grd*Zb'/mb; gb = mean(grd,2);
        mW = mom*mW + gW; mbv = mom*mbv + gb;
        W = W - lr*mW; b = b - lr*mbv;
    else
        gh1 = al(1)*grd; gh2 = al(2)*grd; gh3 = al(3)*grd;
        [du1,gg1,gbe1] = bn_bwd_l(gh1, Wf*Zb+bf, mu1, sg1, g(:,1));
        [du2,gg2,gbe2] = bn_bwd_l(gh2, wd.*Zb+bd, mu2, sg2, g(:,2));
        [du3,gg3,gbe3] = bn_bwd_l(gh3, Zb, mu3, sg3, g(:,3));
        gWf = du1*Zb'/mb; gbf = mean(du1,2);
        gwd = sum(du2.*Zb,2)/mb; gbd = mean(du2,2);
        mWf = mom*mWf + gWf; mbf = mom*mbf + gbf;
        mwd = mom*mwd + gwd; mbd = mom*mbd + gbd;
        mg = mom*mg + [gg1 gg2 gg3]; mbe = mom*mbe + [gbe1 gbe2 gbe3];
        Wf = Wf - lr*mWf; bf = bf - lr*mbf; wd = wd - lr*mwd; bd = bd - lr*mbd;
        g = g - lr*mg; be = be - lr*mbe;
    end
end
if strcmp(mode,'multi_bn')
    sg1 = std(Wf*Z+bf,0,2); sg2 = std(wd.*Z+bd,0,2); sg3 = std(Z,0,2);
    mu1 = mean(Wf*Z+bf,2); mu2 = mean(wd.*Z+bd,2); mu3 = mean(Z,2);
    Wb = al(1)*(g(:,1)./sg1).*Wf + al(2)*diag((g(:,2)./sg2).*wd) + al(3)*diag(g(:,3)./sg3);
    bb = al(1)*((g(:,1)./sg1).*(bf-mu1)+be(:,1)) + al(2)*((g(:,2)./sg2).*(bd-mu2)+be(:,2)) + al(3)*((g(:,3)./sg3).*(0-mu3)+be(:,3));
else
    Wb = W; bb = b;
end
yc = exp_lorentz(Wb*Z + bb, c);
Tf = mean((acosh(max(-c.*(-Tclean(1,:).*yc(1,:) + sum(Tclean(2:end,:).*yc(2:end,:),1)),1+1e-14))/sqrt(c)).^2);
end

function [uh, mu, sg] = bn_fwd_l(u, gam, bet)
mu = mean(u,2); sg = std(u,0,2);
uh = gam.*(u-mu)./sg + bet;
end

function [du, gg, gbe] = bn_bwd_l(gh, u, mu, sg, gam)
M2 = size(u,2);
xhat = (u-mu)./sg;
du = (gam./sg).*(gh - mean(gh,2) - xhat.*mean(gh.*xhat,2));
gg = sum(gh.*xhat,2)/M2; gbe = mean(gh,2);
end

function both(fid, varargin)
fprintf(fid, varargin{:}); if fid ~= 1, fprintf(1, varargin{:}); end
end
