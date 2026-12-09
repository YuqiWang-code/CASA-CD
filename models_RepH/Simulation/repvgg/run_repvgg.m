function run_sim_main()
% LRepVGG（洛伦兹结构重参数化）仿真验证主程序
% 输出: results_summary.txt 与 stability.png 到本文件所在目录
BASE = fileparts(mfilename('fullpath'));
if isempty(BASE), BASE = 'F:\Code_Repositories_2\CursorCode\CASA-CD\models_RepH\Simulation\repvgg'; end
ROOT = fileparts(BASE);   % Simulation 根目录
addpath(genpath(ROOT));
fid = fopen(fullfile(ROOT, 'results', 'results_summary.txt'), 'w');

both(fid, '==================================================================\n');
both(fid, 'LRepVGG Simulation  (Lorentz structural re-parameterization)\n');
both(fid, 'run time: %s\n', datestr(now));
both(fid, '==================================================================\n\n');

%% ---------------- Exp 0: exp/log sanity ----------------
both(fid, '--- Exp 0: exp_o / log_o round-trip and manifold constraint ---\n');
rng(0);
n0 = 8; c0 = 1.0;
z0 = 0.5*randn(n0, 50);
y0 = exp_lorentz(z0, c0);
z1 = log_lorentz(y0, c0);
rt_err = max(abs(z1 - z0), [], 'all');
man_err = max(abs(-y0(1,:).^2 + sum(y0(2:end,:).^2, 1) + 1/c0));
both(fid, '  round-trip max err |log(exp(z))-z| : %.3e\n', rt_err);
both(fid, '  manifold err |<y,y>_L + 1/c|     : %.3e\n\n', man_err);

%% ---------------- Exp 1: training vs deploy equivalence ----------------
both(fid, '--- Exp 1: multi-branch training == folded deploy (main result) ---\n');
n = 16; c = 1.0; N = 200;
rng(7);
blk = repblock_init(n, c);
z = 0.3*randn(n, N);
x = exp_lorentz(z, c);
yt = repblock_forward(blk, x);
[Wbar, bbar, np_tr, np_dp] = repblock_fold(blk);
yd = repblock_deploy(Wbar, bbar, x, c);
e_abs = max(abs(yt - yd), [], 'all');
e_rel = max(abs(yt - yd)./(1 + abs(yd)), [], 'all');
m_tr = max(abs(-yt(1,:).^2 + sum(yt(2:end,:).^2, 1) + 1/c));
m_dp = max(abs(-yd(1,:).^2 + sum(yd(2:end,:).^2, 1) + 1/c));
both(fid, '  n=%d c=%.1f N=%d, 4 branches (full/diag/identity/seq), 3 with tangent BN\n', n, c, N);
both(fid, '  max |y_train - y_deploy| abs : %.3e\n', e_abs);
both(fid, '  max relative error          : %.3e\n', e_rel);
both(fid, '  manifold err (train/deploy) : %.3e / %.3e\n\n', m_tr, m_dp);

%% ---------------- Exp 2: parameter / MAC count ----------------
both(fid, '--- Exp 2: parameter and MAC count ---\n');
both(fid, '  trainable params : %d  (branches + BN gamma/beta)\n', np_tr);
both(fid, '  deploy params    : %d  (single W (n x n) + bias)\n', np_dp);
both(fid, '  param ratio      : %.2fx  -> deploy saves %.1f%% of params\n', ...
     np_tr/np_dp, 100*(1 - np_dp/np_tr));
mac_tr = N*( (n*n + n) + 2*(n*n + n) + (n*n + n) + (2*n*n + n) + 2*n*n ); % full+diag+id+seq + BN approx
both(fid, '  train-forward MACs (N=%d samples): ~%d ; deploy: %d  (ratio %.2fx)\n\n', ...
     N, mac_tr, N*(n*n + n), mac_tr/(N*(n*n + n)));

%% ---------------- Exp 3: no-op guard (branches really contribute) ----------------
both(fid, '--- Exp 3: branches contribute (no-op guard) ---\n');
blk1 = blk; blk1.br = blk.br(1);           % 只保留 full 分支
y1 = repblock_forward(blk1, x);
d_noop = max(abs(yt - y1), [], 'all');
both(fid, '  max |multi-branch - single(full)-branch| : %.3e  (must be >> 0)\n\n', d_noop);

%% ---------------- Exp 4: manifold aggregation is NOT foldable ----------------
both(fid, '--- Exp 4: Einstein-midpoint aggregation cannot be re-parameterized ---\n');
n4 = 4; c4 = 1.0; M = 500;
rng(3);
W1 = 0.2*randn(n4); b1 = 0.2*randn(n4,1);
W2 = 0.2*randn(n4); b2 = 0.2*randn(n4,1);
z4 = 0.4*randn(n4, M);
v1 = W1*z4 + b1; v2 = W2*z4 + b2;
yA = exp_lorentz(v1, c4); yB = exp_lorentz(v2, c4);
yT = exp_lorentz(v1 + v2, c4);                    % 切空间和（可折叠聚合）
fT = log_lorentz(yT, c4);                         % = v1+v2，仿射
yM = zeros(n4+1, M); fM = zeros(n4, M);
for k = 1:M
    yM(:,k) = einstein_midpoint([yA(:,k), yB(:,k)], [0.5;0.5], c4);
    fM(:,k) = log_lorentz(yM(:,k), c4);
end
d_TM = sqrt(lorentz_dist2(yT, yM, c4));
% 交叉验证：Einstein 中点（Hypformer Eq.4 / HNN++ 形式）= 加权环境向量和 / Lorentz 范数
Ssum = 0.5*yA + 0.5*yB;
den  = sqrt(-(-Ssum(1,:).^2 + sum(Ssum(2:end,:).^2, 1)));
yM2  = Ssum ./ den;
d_MM2 = max(abs(yM - yM2), [], 'all');
Xd = [z4; ones(1, M)];                            % 仿射拟合设计矩阵
CoefT = fT * pinv(Xd); residT = fT - CoefT*Xd;
CoefM = fM * pinv(Xd); residM = fM - CoefM*Xd;
both(fid, '  Lorentz dist(tangent-sum, Einstein-midpoint): mean %.4f  max %.4f\n', mean(d_TM), max(d_TM));
both(fid, '  cross-check: midpoint == weighted-ambient-sum / Lorentz-norm, max diff %.3e\n', d_MM2);
both(fid, '  affine-fit resid (tangent-sum)  RMS : %.3e   (affine -> ~0)\n', sqrt(mean(residT(:).^2)));
both(fid, '  affine-fit resid (midpoint)     RMS : %.3e   (NOT affine -> no single-branch deploy)\n\n', sqrt(mean(residM(:).^2)));

%% ---------------- Exp 5: isometry (SO(1,n)) branches are not foldable ----------------
both(fid, '--- Exp 5: Lorentz-isometry branches fail folding ---\n');
rng(5);
d1 = randn(n4,1); d1 = d1/norm(d1);
d2 = randn(n4,1); d2 = d2/norm(d2);
B1 = lorentz_boost(0.5, d1); B2 = lorentz_boost(0.8, d2);
S  = 0.5*B1 + 0.5*B2;
both(fid, '  group err B1 (boost)      : %.3e  (~0, isometry)\n', lorentz_group_err(B1));
both(fid, '  group err B2*B1 (product) : %.3e  (~0, group closed under composition)\n', lorentz_group_err(B2*B1));
both(fid, '  group err 0.5*B1+0.5*B2   : %.3e  (>>0: weighted SUM of isometries is not an isometry)\n', lorentz_group_err(S));
x5 = exp_lorentz(0.3*randn(n4, 20), c4);
Sx = S*x5;
both(fid, '  manifold err of S*x (ambient affine combo): %.3e  (>>0: leaves the hyperboloid)\n', ...
     max(abs(-Sx(1,:).^2 + sum(Sx(2:end,:).^2, 1) + 1/c4)));
% 单 boost 的切空间表示是否仿射？
fB = log_lorentz(B1 * exp_lorentz(z4, c4), c4);
CoefB = fB * pinv(Xd); residB = fB - CoefB*Xd;
both(fid, '  affine-fit resid of z -> log_o(B1 exp_o(z)): %.3e  (NOT affine: isometry branch is outside the foldable family)\n\n', sqrt(mean(residB(:).^2)));

%% ---------------- Exp 6: numerical stability boundary ----------------
both(fid, '--- Exp 6: equivalence error vs input scale and curvature ---\n');
cs = [0.1, 1, 10];
ss = logspace(-1.5, 1.3, 25);
err = zeros(numel(cs), numel(ss));
n6 = 8; N6 = 64;
blk6 = repblock_init(n6, 1.0);   % 分支权重尺度与 c 无关
for ci = 1:numel(cs)
    c6 = cs(ci);
    blk6.c = c6;               % 前向的 log/exp 必须与输入曲率一致
    [Wb, bb] = repblock_fold(blk6);
    for si = 1:numel(ss)
        z6 = ss(si)*randn(n6, N6);
        x6 = exp_lorentz(z6, c6);
        yt6 = repblock_forward(blk6, x6);
        yd6 = repblock_deploy(Wb, bb, x6, c6);
        e = max(abs(yt6 - yd6)./(1 + abs(yd6)), [], 'all');
        if ~isfinite(e), e = Inf; end
        err(ci, si) = e;
    end
    th = find(err(ci,:) > 1e-8, 1);
    if isempty(th)
        both(fid, '  c=%.1f: rel err < 1e-8 over whole range (max %.2e)\n', c6, max(err(ci,:)));
    else
        both(fid, '  c=%.1f: rel err > 1e-8 first at input scale s = %.3g\n', c6, ss(th));
    end
end
both(fid, '  (analytic overflow limit: ||v|| = 709.8/sqrt(c); for c=1 input scale s would need ~40x here)\n\n');
f1 = figure('Visible','off');
loglog(ss, err', 'LineWidth', 1.5);
set(gca, 'XScale', 'log', 'YScale', 'log');
xlabel('input scale s  (z ~ s * N(0,I))'); ylabel('max relative equiv. error');
legend({'c = 0.1', 'c = 1.0', 'c = 10'}, 'Location', 'northwest');
yline(1e-8, '--', '1e-8');
grid on; title('LRepVGG: fold equivalence error vs input scale');
try, exportgraphics(f1, fullfile(ROOT, 'results', 'stability.png'), 'Resolution', 150);
catch, print(f1, '-dpng', '-r150', fullfile(ROOT, 'results', 'stability.png')); end

%% ---------------- Exp 7: each branch receives nonzero gradient ----------------
both(fid, '--- Exp 7: finite-difference gradient check (each branch gets gradient) ---\n');
rng(9);
n7 = 8; c7 = 1.0;
blk7 = repblock_init(n7, c7);
x7 = exp_lorentz(0.3*randn(n7, 5), c7);
t7 = exp_lorentz(0.3*randn(n7, 5), c7);
lossf = @(b) sum(lorentz_dist2(repblock_forward(b, x7), t7, c7));
h = 1e-6;
fd = @(b, fld, i, j) (lossf(pert(b, fld, i, j, h)) - lossf(pert(b, fld, i, j, -h))) / (2*h);
checks = { [1 1], [2 1], [4 1], [4 2] };      % {branch_idx, matrix_idx}: full.W, diag.w, seq.W1, seq.W2
names  = {'full.W(1,1)', 'diag.w(1)', 'seq.W1(1,1)', 'seq.W2(1,1)'};
for q = 1:numel(checks)
    g = fd(blk7, checks{q}(1), checks{q}(2), 1);
    both(fid, '  |dL/d %-12s| = %.3e  (nonzero -> branch participates)\n', names{q}, abs(g));
end
both(fid, '\n==================================================================\n');
both(fid, 'DONE. Results saved to results_summary.txt\n');
fclose(fid);
end

function b = pert(b, br, midx, i, h)
% 扰动分支 br 的第 midx 个参数矩阵的 (i,1) 元素
if br == 1 && midx == 1
    b.br{br}.W(i,1) = b.br{br}.W(i,1) + h;
elseif br == 2 && midx == 1
    b.br{br}.w(i)   = b.br{br}.w(i)   + h;
elseif br == 4 && midx == 1
    b.br{br}.W1(i,1) = b.br{br}.W1(i,1) + h;
elseif br == 4 && midx == 2
    b.br{br}.W2(i,1) = b.br{br}.W2(i,1) + h;
else
    error('pert: unsupported (%d,%d)', br, midx);
end
end

function both(fid, varargin)
% 同时写结果文件与控制台
fprintf(fid, varargin{:});
fprintf(1, varargin{:});
end
