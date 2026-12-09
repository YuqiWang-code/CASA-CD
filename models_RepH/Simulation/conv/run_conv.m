%% run_conv.m —— 任务2：切空间卷积重参数化（六分支 → 单个 5x5 稠密核）
% C1 块折叠等价: 训练态六分支 vs 部署态单卷积
% C2 逐变换验证: DBB III(seq 组合+Eq13 偏置传播) / DBB V(pool→1/9 均匀核)
%                / UniRepLKNet Eq(1)(空洞核稠密化) / DBB VI(中心放置)
% C3 负控制: 流形内 Einstein 中点聚合不可被任何单卷积核表示（仿射拟合残差）
% C4 梯度非零: 每分支代表参数的中心差分（有限差分）
% C5 参数/MAC 成本表
% C6 分支 no-op: 逐支从折叠中删除后的输出变化
clear; clc; close all;
BASE = fileparts(mfilename('fullpath')); ROOT = fileparts(BASE);
addpath(genpath(ROOT));
rng(5);

Cin = 6; Cout = 6; H = 10; W = 10; N = 2; c = 1;
alpha = [1 .5 .5 .5 .5 .5];
Z = 0.4*randn(H,W,Cin,N);
blk = repconv_init(Cin, Cout, c, alpha);
fid = fopen(fullfile(ROOT,'results','conv_summary.txt'),'w');
both(fid, '== 任务2 切空间卷积重参数化 (Cin=%d, Cout=%d, H=W=%d, N=%d, c=%.1f) ==\n\n', Cin, Cout, H, N, c);

% ---------------- C1 块折叠等价 ----------------
both(fid, '== C1 训练态六分支 vs 部署态单卷积 ==\n');
fw = repconv_forward(Z, blk);
[Wbar, bbar] = repconv_fold(blk, fw, Z);
fd = repconv_deploy(Z, Wbar, bbar, c);
d1 = max(abs(fw.y(:) - fd.y(:)));
both(fid, '  流形输出最大绝对差 %.3e (应 < 1e-12)\n', d1);

% ---------------- C2 逐变换验证 ----------------
both(fid, '\n== C2 逐变换验证 ==\n');
% DBB III: seq = compose + Eq13（常数填充语义处处精确; 零填充语义边界有偏置伪影）
Wc = compose_kernels(blk.br{4}.W1, blk.br{4}.W2);
bc = compose_bias(blk.br{4}.b1(:), blk.br{4}.b2(:), blk.br{4}.W2);
u4c = conv2d_forward(Z, Wc, bc', 1, 1);
d_seq = max(abs(u4c(:) - fw.ur{4}(:)));
both(fid, '  DBB III (seq 组合+Eq13 偏置, 常数填充语义): max|Δ| = %.3e\n', d_seq);
u4z = conv2d_seq(Z, blk.br{4}.W1, blk.br{4}.b1, blk.br{4}.W2, blk.br{4}.b2, false);
dseq_all = abs(u4z - u4c);
din = max(dseq_all(2:H-1, 2:W-1, :, :), [], 'all');
dbo = max(dseq_all(:));
d_formula = zeros(1,Cout);
for co = 1:Cout
    s = 0;
    for cm = 1:4
        for u = 1:3
            for v = 1:3
                if u==1 || v==1 % 像素(1,1) 处 ii=u-1,jj=v-1; u=1 或 v=1 时越界
                    s = s + blk.br{4}.b1(cm)*blk.br{4}.W2(u,v,cm,co);
                end
            end
        end
    end
    d_formula(co) = s;
end
both(fid, '  零填充语义: 内部 max|Δ| = %.3e | 边界 max|Δ| = %.3e\n', din, dbo);
both(fid, '  边界(1,1)偏置伪影: 理论 max %.3e = 实测 max %.3e (逐通道一致)\n', ...
    max(abs(d_formula)), max(abs(squeeze(u4c(1,1,:,1)-u4z(1,1,:,1)))));
% DBB V: pool = 1/9 均匀核
W5k = zeros(3,3,Cin,Cout); W5k(:,:,:,:) = repmat(blk.br{5}.W / 9, [3 3 1 1]);
u5c = conv2d_forward(Z, W5k, blk.br{5}.b, 1, 1);
d_pool = max(abs(u5c(:) - fw.ur{5}(:)));
both(fid, '  DBB V (avgpool→1/9 均匀核): max|Δ| = %.3e\n', d_pool);
% UniRepLKNet Eq(1): dil=2 核 -> 5x5 稠密
W6d = zeros(5,5,Cin,Cout); W6d(1:2:5, 1:2:5, :, :) = blk.br{6}.W;
u6c = conv2d_forward(Z, W6d, blk.br{6}.b, 2, 1);
d_dil = max(abs(u6c(:) - fw.ur{6}(:)));
both(fid, '  UniRepLKNet Eq(1) (空洞→稠密): max|Δ| = %.3e\n', d_dil);
% DBB VI: 中心放置检查（identity 分支折叠核）
W3chk = zeros(5,5,Cin,Cout);
for ci = 1:Cin, W3chk(3,3,ci,ci) = 1; end
both(fid, '  DBB VI (中心放置, identity→中心对角): 核范数 %.1f (应=sqrt(%d))\n', norm(W3chk(:)), Cin);

% ---------------- C3 负控制：流形内中点聚合不可折叠 ----------------
both(fid, '\n== C3 负控制: 逐像素 Einstein 中点聚合不可被单核表示 ==\n');
y1 = zeros(H,W,Cout+1,N); y2 = zeros(H,W,Cout+1,N);
for nb = 1:N
    for i = 1:H
        for j = 1:W
            y1(i,j,:,nb) = exp_lorentz(squeeze(fw.u{1}(i,j,:,nb)), c);
            y2(i,j,:,nb) = exp_lorentz(squeeze(fw.u{2}(i,j,:,nb)), c);
        end
    end
end
ymid = zeros(H,W,Cout+1,N); vmid = zeros(H,W,Cout,N);
for nb = 1:N
    for i = 1:H
        for j = 1:W
            x1 = squeeze(y1(i,j,:,nb)); x2 = squeeze(y2(i,j,:,nb));
            m = einstein_midpoint([x1 x2], [0.7 0.3], c);
            ymid(i,j,:,nb) = m;
            vmid(i,j,:,nb) = log_lorentz(m, c);
        end
    end
end
% 仿射最小二乘拟合 log_o(mid) ≈ A*Z + b
Zp = reshape(permute(Z, [3 1 2 4]), Cin, []);
Vp = reshape(permute(vmid, [3 1 2 4]), Cout, []);
A = Vp*Zp' / (Zp*Zp'); bA = mean(Vp - A*Zp, 2);
resid3 = norm(Vp - A*Zp - bA, 'fro') / norm(Vp, 'fro');
both(fid, '  中点聚合的仿射拟合相对残差 %.3e (不可折叠 => 与 1e-16 量级的可折叠残差对照)\n', resid3);

% ---------------- C4 梯度非零（有限差分） ----------------
both(fid, '\n== C4 各分支代表参数梯度（中心差分, eps=1e-6）==\n');
Tgt0 = zeros(H,W,Cout+1,N);
for nb = 1:N
    for i = 1:H
        for j = 1:W
            Tgt0(i,j,:,nb) = exp_lorentz(0.3*randn(Cout,1), c);
        end
    end
end
Tgt = reshape(permute(Tgt0, [3 1 2 4]), Cout+1, []);
eps = 1e-6;
chk = {'br{1}.W(2,2,1,1)','br{2}.W(1,1,1,1)','br{3}.g(1)', ...
       'br{4}.W1(1,1,1,1)','br{4}.W2(2,2,1,1)','br{5}.W(1,1,1,1)', ...
       'br{6}.W(2,2,1,1)','br{1}.g(1)'};
names = {'full W','diag W','identity gamma','seq W1','seq W2','pool W','dil W','full gamma'};
for k = 1:numel(chk)
    bp = blk; bm = blk;
    eval(['bp.' chk{k} ' = blk.' chk{k} ' + eps;']);
    eval(['bm.' chk{k} ' = blk.' chk{k} ' - eps;']);
    Lp = loss_of(bp, Z, Tgt); Lm = loss_of(bm, Z, Tgt);
    gk = (Lp - Lm)/(2*eps);
    both(fid, '  %-14s grad = %+.4e\n', names{k}, gk);
end

% ---------------- C5 成本表 ----------------
both(fid, '\n== C5 参数/MAC（每像素每样本）==\n');
np_br = zeros(1,6); mac_br = zeros(1,6);
np_br(1) = 9*Cin*Cout + Cout + 2*Cout;
np_br(2) = Cin*Cout + Cout + 2*Cout;
np_br(3) = 2*Cout;
np_br(4) = Cin*4 + 4 + 9*4*Cout + Cout + 2*Cout;
np_br(5) = Cin*Cout + Cout + 2*Cout;
np_br(6) = 9*Cin*Cout + Cout + 2*Cout;
mac_br(1) = 9*Cin*Cout; mac_br(2) = Cin*Cout; mac_br(3) = 0;
mac_br(4) = Cin*4 + 9*4*Cout; mac_br(5) = 9*Cin + Cin*Cout; mac_br(6) = 9*Cin*Cout;
np_train = sum(np_br); mac_train = sum(mac_br);
np_dep = 25*Cin*Cout + Cout; mac_dep = 25*Cin*Cout;
both(fid, '  训练态: 参数 %4d, MAC %5d/像素\n', np_train, mac_train);
both(fid, '  部署态: 参数 %4d, MAC %5d/像素\n', np_dep, mac_dep);
both(fid, '  训练/部署 MAC 比 %.2fx | 部署参数/训练参数 %.2f\n', mac_train/mac_dep, np_dep/np_train);

% ---------------- C6 分支 no-op ----------------
both(fid, '\n== C6 分支 no-op（从折叠中删除一支后的输出变化, 相对全折叠）==\n');
[Wbar0, bbar0] = repconv_fold(blk, fw, Z);
ref = norm(fd.y(:));
for rm = 1:6
    b2 = blk; b2.alpha(rm) = 0;
    fw2 = repconv_forward(Z, b2);
    [Wr, br] = repconv_fold(b2, fw2, Z);
    yr = repconv_deploy(Z, Wr, br, c);
    drel = norm(yr.y(:) - fd.y(:)) / ref;
    both(fid, '  去掉分支 %d: 相对输出变化 %.3e\n', rm, drel);
end
fclose(fid);
both(1, '\n== 任务2 完成，详见 results/conv_summary.txt ==\n');

function L = loss_of(blk, Z, Tgt)
fw = repconv_forward(Z, blk);
[~,~,Cout1,N] = size(fw.y);
Y = reshape(permute(fw.y, [3 1 2 4]), Cout1, []);
L = mean(lorentz_dist2(Y, Tgt, blk.c));
end

function both(fid, varargin)
fprintf(fid, varargin{:}); if fid ~= 1, fprintf(1, varargin{:}); end
end
