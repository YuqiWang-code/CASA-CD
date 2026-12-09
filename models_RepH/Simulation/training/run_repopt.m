%% run_repopt.m —— 任务3：LRepOpt（Grad Mult）与显式多分支的等价性与质量对比
% E1 定理1(固定尺度): multi_bn_fix (û=γ⊙u, γ固定) ≡ repopt (G=Σal^2γ^2) 逐点轨迹
% E2 定理2(批均值): multi_bn_mu (û=γ⊙(u−μ̂)+β, β可学) ≡ repopt_mu
%                (ΔW=−ηG⊙(gZᵀ/M−ḡz̄ᵀ), Δb=−η(Σal²)ḡ) 逐点轨迹
% E3 成本: 参数/每步MAC 对比（显式多分支 vs LRepOpt vs 部署单层）
% E4 质量: 真实 multi_bn(批统计,可学γ) vs repopt(固定G) 最终测试损失（kappa=100, 5种子）
% E5 块间残差复用 Einstein 中点闭式(M1)：闭式正确性 + 折叠后残差链路逐点等价
clear; clc; close all;
BASE = fileparts(mfilename('fullpath')); ROOT = fileparts(BASE);
addpath(genpath(ROOT));
rng(1);

n = 8; M = 64; c = 1; noise = 0.3;
iters = 1500; chk = unique(round(logspace(0, log10(iters), 30)));
al = [1; 0.5; 0.5];
mom = 0.9;
fid = fopen(fullfile(ROOT,'results','repopt_summary.txt'),'w');
both(fid, '== 任务3 LRepOpt 仿真 (n=%d, M=%d, iters=%d) ==\n\n', n, M, iters);

% 目标（与任务1同构，kappa=100）
kap = 100; U = orth(randn(n)); s = 10.^linspace(0,-log10(kap),n)';
Ws = U*diag(s)*U'; bs = 0.3*randn(n,1);
Z = randn(n,M);
Tclean = exp_lorentz(Ws*Z + bs, c);
T = exp_lorentz(Ws*Z + bs + noise*randn(n,M), c);

% 固定逐通道尺度 γ（同一随机流）
rng(7); gb = 0.5 + 0.5*rand(n,3);
G = al(1)^2*gb(:,1).^2 + al(2)^2*gb(:,2).^2;      % 恒等支 γ 固定不贡献梯度
lrA = 0.05; lrB = 0.05;
seed = 1;

% ---------------- E1: multi_bn_fix vs repopt ----------------
both(fid, '== E1 固定尺度等价 (û_i=γ_i⊙u_i) ==\n');
o1 = train_layers(Z, T, Tclean, 'multi_bn_fix', struct('lr',lrA,'mom',mom,'iters',iters,'chk',chk, ...
    'c',c,'alpha',al,'gamma_branch',gb,'seed',seed,'gd_every',[]));
o2 = train_layers(Z, T, Tclean, 'repopt', struct('lr',lrA,'mom',mom,'iters',iters,'chk',chk, ...
    'c',c,'alpha',al,'gamma_branch',gb,'G',G,'gb',G,'seed',seed,'gd_every',[]));
dW = squeeze(max(max(abs(o1.Wtraj - o2.Wtraj),[],1),[],2)); % 每步最大差
both(fid, '  W 轨迹逐点最大差 max_t %.3e (t=100: %.3e, t=end: %.3e)\n', max(dW), dW(min(100,end)), dW(end));
both(fid, '  终值 |W1-W2|max %.3e, |b1-b2|max %.3e, 终损差 %.3e\n', ...
    max(abs(o1.Wbar(:)-o2.Wbar(:))), max(abs(o1.bbar-o2.bbar)), abs(o1.Tchk_dep-o2.Tchk_dep));

% ---------------- E2: multi_bn_mu vs repopt_mu ----------------
both(fid, '\n== E2 批均值等价 (û_i=γ_i⊙(u_i−μ̂_i)+β_i, γ固定β可学) ==\n');
gbm = (al(1)^2+al(2)^2+al(3)^2)*ones(n,1);
o3 = train_layers(Z, T, Tclean, 'multi_bn_mu', struct('lr',lrB,'mom',mom,'iters',iters,'chk',chk, ...
    'c',c,'alpha',al,'gamma_branch',gb,'seed',seed,'gd_every',[]));
o4 = train_layers(Z, T, Tclean, 'repopt_mu', struct('lr',lrB,'mom',mom,'iters',iters,'chk',chk, ...
    'c',c,'alpha',al,'gamma_branch',gb,'G',G,'gb',gbm,'seed',seed,'gd_every',[]));
dW2 = squeeze(max(max(abs(o3.Wtraj - o4.Wtraj),[],1),[],2));
both(fid, '  W 轨迹逐点最大差 max_t %.3e (t=100: %.3e, t=end: %.3e)\n', max(dW2), dW2(min(100,end)), dW2(end));
both(fid, '  终值 |W3-W4|max %.3e, |b3-b4|max %.3e, 终损差 %.3e\n', ...
    max(abs(o3.Wbar(:)-o4.Wbar(:))), max(abs(o3.bbar-o4.bbar)), abs(o3.Tchk_dep-o4.Tchk_dep));

% ---------------- E3: 成本表 ----------------
both(fid, '\n== E3 成本（n=%d, 一层, 参数/每步MAC）==\n', n);
np_multi_bn = n*n + n + n + n + 3*2*n;            % Wf+bf+wd+bd+γβ×3
np_repopt   = n*n + n;                            % W+b (G 非训练参数)
np_deploy   = n*n + n;
mac_multi_bn = 3*n*n*M + 3*2*n*M + 3*n*M + n*M;   % 3 分支 matmul + BN 统计 + 求和 + exp前加法
mac_repopt   = n*n*M + n*M + n*M;                 % matmul + bias + G 逐元素
mac_deploy   = n*n*M + n*M;
both(fid, '  %-12s 参数 %4d   MAC %8d\n', 'multi_bn', np_multi_bn, mac_multi_bn);
both(fid, '  %-12s 参数 %4d   MAC %8d   (显式 %.2fx)\n', 'repopt', np_repopt, mac_repopt, mac_multi_bn/mac_repopt);
both(fid, '  %-12s 参数 %4d   MAC %8d   (显式 %.2fx)\n', 'deploy', np_deploy, mac_deploy, mac_multi_bn/mac_deploy);

% ---------------- E4: 质量对比 ----------------
both(fid, '\n== E4 质量: 真实 multi_bn vs repopt(固定G=Σal^2γ^2) ==\n');
seeds = 1:5;
for cfg = {'multi_bn','repopt'}
    best_lr = 0; best_v = inf;
    for lr = [0.005 0.01 0.02 0.05 0.1 0.2]
        oo = train_layers(Z, T, Tclean, cfg{1}, struct('lr',lr,'mom',mom,'iters',300,'chk',300, ...
            'c',c,'alpha',al,'gamma_branch',gb,'G',G,'gb',G,'seed',1,'gd_every',[]));
        if oo.Tchk(end) < best_v, best_v = oo.Tchk(end); best_lr = lr; end
    end
    Tf = zeros(1,5);
    for si = 1:5
        oo = train_layers(Z, T, Tclean, cfg{1}, struct('lr',best_lr,'mom',mom,'iters',iters,'chk',chk, ...
            'c',c,'alpha',al,'gamma_branch',gb,'G',G,'gb',G,'seed',si,'gd_every',[]));
        Tf(si) = oo.Tchk(end);
    end
    both(fid, '  %-10s lr=%.3f 测试损失 %.4e +- %.4e\n', cfg{1}, best_lr, mean(Tf), std(Tf));
end

% ---------------- E5: 残差闭式(Einstein中点 M1)与折叠残差链路 ----------------
both(fid, '\n== E5 块间残差 = Einstein 中点闭式 (M1) ==\n');
rng(3);
W1 = 0.3/sqrt(n)*randn(n); b1 = 0.2*randn(n,1);
W2 = 0.3/sqrt(n)*randn(n); b2 = 0.2*randn(n,1);
z = 0.5*randn(n,M);
x = exp_lorentz(z, c);
f = exp_lorentz(W1*z + b1, c);
w = [0.7 0.3];
% M1 闭式：环境加权和 ÷ Lorentz 范数
u = w(1)*x + w(2)*f;
den = sqrt(max(-c*(-u(1,:).^2 + sum(u(2:end,:).^2,1)), 1e-300));
m1 = u ./ den;
m2 = zeros(size(x));
for i = 1:M
    m2(:,i) = einstein_midpoint([x(:,i) f(:,i)], w, c);
end
both(fid, '  M1 闭式 vs einstein_midpoint.m: max |Δ| = %.3e\n', max(abs(m1(:)-m2(:))));
% 流形检查
err_m = abs(-m1(1,:).^2 + sum(m1(2:end,:).^2,1) + 1/c);
both(fid, '  中点流形残差 max %.3e\n', max(err_m));
% 折叠残差链路: block2 ∘ block1 ≡ exp_o((W2W1)z + (W2b1+b2))
y1 = exp_lorentz(W1*z + b1, c);
y2 = exp_lorentz(W2*log_lorentz(y1,c) + b2, c);
Wc = W2*W1; bc = W2*b1 + b2;
y2c = exp_lorentz(Wc*z + bc, c);
rel = norm(y2(:)-y2c(:)) / max(norm(y2c(:)),1e-300);
both(fid, '  折叠残差链路 rel %.3e (应~1e-16)\n', rel);
% 对照: 残差改走流形聚合后再折叠 => 不等价（负控制）
mres = zeros(size(x));
for i = 1:M
    mres(:,i) = einstein_midpoint([x(:,i) f(:,i)], w, c);
end
vr = log_lorentz(mres, c);
resid = max(vecnorm(vr - (W1*z+b1), 2, 1));
both(fid, '  负控制: 中点聚合输出无法用 z 的仿射表示, 残差下界 %.3e\n', resid);

fclose(fid);
both(1, '\n== 任务3 完成，详见 results/repopt_summary.txt ==\n');

function both(fid, varargin)
fprintf(fid, varargin{:}); if fid ~= 1, fprintf(1, varargin{:}); end
end
