%% run_training_ablation.m —— 任务1：多分支训练收益的机制复现与消融
% 问题：v1 玩具训练里多分支反而收敛更慢（无 BN，α 只是常数缩放）。
% 假设：RepVGG 式训练收益来自逐通道预条件（分支 BN 的 gamma/sigma 与分支权重 alpha
%       共同构成折叠等效梯度乘子 G_c = Σ al_i^2 (gam_i/sig_i)^2），而非分支本身。
% 设计：{single, single_bn, multi, multi_bn} × 条件数 kappa ∈ {1,10,100,1000} × 5 种子，
%       真实函数为单仿射层（含噪目标），指标 = 无噪测试损失、收敛步数、折叠一致性、
%       梯度多样性、分支 no-op（去掉任一支后测试损失变化）。
clear; clc; close all;
BASE = fileparts(mfilename('fullpath')); ROOT = fileparts(BASE);
addpath(genpath(ROOT));
rng(1);

n = 8; M = 64; c = 1; noise = 0.3;
iters = 3000; chk = unique(round(logspace(0, log10(iters), 40)));
al = [1; 0.5; 0.5];
configs = {'single','single_bn','multi','multi_bn'};
kappas = [1 10 100 1000];
seeds = 1:5;
lr_grid = [0.005 0.01 0.02 0.05 0.1 0.2];
mom = 0.9;

fid = fopen(fullfile(ROOT,'results','ablation_summary.txt'),'w');
both(fid, '== 任务1 训练收益消融 (n=%d, M=%d, noise=%.2f, iters=%d, seeds=%d) ==\n', n, M, noise, iters, numel(seeds));
both(fid, '真实函数: 单切空间仿射层 W* (条件数 kappa), b*; 目标=exp_o(W*z+b*+噪声)\n\n');

Wstar = cell(numel(kappas),1); bstar = zeros(n,1);
Z = randn(n,M);
for ki = 1:numel(kappas)
    kap = kappas(ki);
    U = orth(randn(n));
    s = 10.^linspace(0, -log10(kap), n)';
    Wstar{ki} = U*diag(s)*U';
end
bstar = 0.3*randn(n,1);
Tclean = cell(numel(kappas),1); T = cell(numel(kappas),1);
for ki = 1:numel(kappas)
    Tclean{ki} = exp_lorentz(Wstar{ki}*Z + bstar, c);
    T{ki} = exp_lorentz(Wstar{ki}*Z + bstar + noise*randn(n,M), c);
end

% 每配置每 kappa：先 lr 预扫（seed 1），再全种子训练
res = struct();
for ci = 1:numel(configs)
    cfg = configs{ci};
    both(fid, '---- 配置 %s ----\n', cfg);
    for ki = 1:numel(kappas)
        kap = kappas(ki);
        % lr 预扫
        best_lr = 0; best_v = inf;
        for lr = lr_grid
            o = train_layers(Z, T{ki}, Tclean{ki}, cfg, struct('lr',lr,'mom',mom, ...
                'iters',300,'chk',300,'c',c,'alpha',al,'seed',1,'gd_every',[]));
            if o.Tchk(end) < best_v, best_v = o.Tchk(end); best_lr = lr; end
        end
        Lf = zeros(numel(seeds),1); Tf = zeros(numel(seeds),1); st = zeros(numel(seeds),1);
        fldchk = zeros(numel(seeds),1);
        for si = 1:numel(seeds)
            o = train_layers(Z, T{ki}, Tclean{ki}, cfg, struct('lr',best_lr,'mom',mom, ...
                'iters',iters,'chk',chk,'c',c,'alpha',al,'seed',seeds(si),'gd_every',25));
            Lf(si) = o.Lchk(end); Tf(si) = o.Tchk(end);
            fldchk(si) = abs(o.Tchk_dep - o.Tchk(end));
            ii = find(o.Tchk < 1e-2, 1);
            if isempty(ii), st(si) = inf; else, st(si) = chk(ii); end
            if si == 1 && ki == 3 && strcmp(cfg,'multi_bn'), gd1 = o.gd; end
        end
        res.(cfg).Tf{ki} = Tf; res.(cfg).st{ki} = st; res.(cfg).lr{ki} = best_lr;
        res.(cfg).fld{ki} = fldchk;
        both(fid, 'kappa=%4d lr=%.3f | 测试损失 %.4e +- %.4e | 收敛步数 %.0f +- %.0f | 折叠差 max %.2e\n', ...
            kap, best_lr, mean(Tf), std(Tf), mean(st), std(st), max(fldchk));
        if ki == 1 && strcmp(cfg,'single'), Tsingle = Tf; end
    end
    both(fid, '\n');
end

% 分支 no-op（kappa=100, multi_bn）：逐支删除后测试损失变化
both(fid, '== 分支 no-op (multi_bn, kappa=100) ==\n');
o = train_layers(Z, T{3}, Tclean{3}, 'multi_bn', struct('lr',res.multi_bn.lr{3},'mom',mom, ...
    'iters',iters,'chk',chk,'c',c,'alpha',al,'seed',1,'gd_every',[]));
br = o.br;
sg1 = std(br.Wf*Z+br.bf,0,2); sg2 = std(br.wd.*Z+br.bd,0,2); sg3 = std(Z,0,2);
mu1 = mean(br.Wf*Z+br.bf,2); mu2 = mean(br.wd.*Z+br.bd,2); mu3 = mean(Z,2);
g = br.g; be = br.be;
contrib = {'full','diag','identity'};
fullT = o.Tchk_dep;
for rm = 1:3
    Wt = al(1)*(g(:,1)./sg1).*br.Wf + al(2)*diag((g(:,2)./sg2).*br.wd) + al(3)*diag(g(:,3)./sg3);
    bt = al(1)*((g(:,1)./sg1).*(br.bf-mu1)+be(:,1)) + al(2)*((g(:,2)./sg2).*(br.bd-mu2)+be(:,2)) + al(3)*((g(:,3)./sg3).*(0-mu3)+be(:,3));
    if rm==1, Wt = Wt - al(1)*(g(:,1)./sg1).*br.Wf; bt = bt - al(1)*((g(:,1)./sg1).*(br.bf-mu1)+be(:,1));
    elseif rm==2, Wt = Wt - al(2)*diag((g(:,2)./sg2).*br.wd); bt = bt - al(2)*((g(:,2)./sg2).*(br.bd-mu2)+be(:,2));
    else, Wt = Wt - al(3)*diag(g(:,3)./sg3); bt = bt - al(3)*((g(:,3)./sg3).*(0-mu3)+be(:,3)); end
    yd = exp_lorentz(Wt*Z + bt, c);
    Lt = mean((acosh(max(-c.*(-Tclean{3}(1,:).*yd(1,:) + sum(Tclean{3}(2:end,:).*yd(2:end,:),1)),1+1e-14))/sqrt(c)).^2);
    both(fid, '  去掉 %-9s 支: 测试损失 %.4e (完整 %.4e, Δ %.2e)\n', contrib{rm}, Lt, fullT, Lt-fullT);
end

% 梯度多样性采样（multi_bn, kappa=100, seed 1）已存 gd1
both(fid, '\n== 梯度多样性 (multi_bn, kappa=100, seed1; full支 vs diag支 的 dL/dW 对角余弦) ==\n');
if ~isempty(gd1)
    both(fid, '  t=%5d cos=%+.4f | t=%5d cos=%+.4f | t=%5d cos=%+.4f\n', ...
        gd1(1,1), gd1(1,2), gd1(round(end/2),1), gd1(round(end/2),2), gd1(end,1), gd1(end,2));
end
fclose(fid);

% 画图：kappa=100 四条测试损失曲线（种子平均）
figure('Position',[60 60 900 560]); hold on;
cols = lines(4); legs = {};
for ci = 1:numel(configs)
    Tmean = zeros(1,numel(chk));
    for si = 1:numel(seeds)
        o = train_layers(Z, T{3}, Tclean{3}, configs{ci}, struct('lr',res.(configs{ci}).lr{3},'mom',mom, ...
            'iters',iters,'chk',chk,'c',c,'alpha',al,'seed',seeds(si),'gd_every',[]));
        Tmean = Tmean + o.Tchk/numel(seeds);
    end
    plot(chk, Tmean, 'Color', cols(ci,:), 'LineWidth', 2); legs{end+1} = configs{ci};
end
set(gca,'YScale','log'); grid on;
xlabel('step'); ylabel('test loss (clean, mean over seeds)');
title('任务1: kappa=100 训练收益消融'); legend(legs);
exportgraphics(gcf, fullfile(ROOT,'results','ablation.png'), 'Resolution', 150);

% 汇总到屏幕
both(1, '\n== 汇总（详见 results/ablation_summary.txt）==\n');
for ci = 1:numel(configs)
    both(1, '%s: kappa=1 Tf %.3e | kappa=10 %.3e | kappa=100 %.3e | kappa=1000 %.3e\n', configs{ci}, ...
        mean(res.(configs{ci}).Tf{1}), mean(res.(configs{ci}).Tf{2}), mean(res.(configs{ci}).Tf{3}), mean(res.(configs{ci}).Tf{4}));
end

function both(fid, varargin)
fprintf(fid, varargin{:}); fprintf(1, varargin{:});
end
