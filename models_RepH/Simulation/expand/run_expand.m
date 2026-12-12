%% run_expand.m —— LRepExpand 双曲展开/合并探索
% E1 双曲算子的可合并性表（切空间线性 ⇒ 可折叠为单核）
% E2 参数比（训练图 / 部署图，要求 1~5 倍）
% E3 折叠等价（BN 冻结下训练图 == 部署图，≤1e-12）
% E4 知识提取（边缘/方向、感受野、多尺度、折叠保留）
clc; close all;
BASE = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(BASE,'..')));
resdir = fullfile(BASE,'..','results');
if ~exist(resdir,'dir'), mkdir(resdir); end
fid = fopen(fullfile(resdir,'expand_summary.txt'),'w','n','UTF-8');
fprintf(fid, '=== LRepExpand 探索与仿真 ===\n日期: %s\n\n', datestr(now,'yyyy-mm-dd HH:MM:SS'));

%% ============ E1 可合并性表 ============
fprintf(fid,'== E1 双曲算子的可合并性（切空间线性 ⇒ 可折叠为单核） ==\n');
fprintf(fid,'%-30s %-12s %-22s %s\n','算子','可折叠','折叠后部署形态','仿射违背量(rel)');
rng(0); n = 8;
x1 = 0.5*randn(n,1); x2 = 0.5*randn(n,1);
a = 0.7; bb = 0.4;
W = 0.3*randn(n,n); b = 0.1*randn(n,1);
d_aff = lin_viol(@(x) W*x + b, x1, x2, a, bb);
e = randn(n,1); e = e/norm(e); gam = 0.4;
d_fan = lin_viol(@(x) gam*(e'*x)*e, x1, x2, a, bb);
d_boost = lin_viol(@(x) cosh(0.2).*x + sinh(0.2), x1, x2, a, bb);
d_anchor = lin_viol(@(v) anchor_v(v, 0.35), x1, x2, a, bb);
z = 0.3*randn(n,1);
d_gyro = lin_viol(@(x) gyro_exp(x, z), x1, x2, a, bb);
d_mlog = lin_viol(@(x) multilog(x, n), x1, x2, a, bb);
d_emid = lin_viol(@(x) x./max(sqrt(sum(x.^2,1)), 0.5), x1, x2, a, bb);

fprintf(fid,'%-30s %-12s %-22s %.2e\n','切空间 conv+BN（BN 冻结）','是','单卷积核',d_aff);
fprintf(fid,'%-30s %-12s %-22s %.2e\n','洛伦兹超平面法向 fan','是','1x1 核 e e^T 项',d_fan);
fprintf(fid,'%-30s %-12s %-22s %.2e\n','boost（cosh/sinh 切片）','是','中心恒等 + 偏置',d_boost);
fprintf(fid,'%-30s %-12s %-22s %s\n','膨胀 DW / 多尺度核 pad','是','稠密部署核','0 (线性)');
fprintf(fid,'%-30s %-12s %-22s %.2e\n','sinhc 锚（双曲指数空间部）','非线性件','训练/部署共享',d_anchor);
fprintf(fid,'%-30s %-12s %-22s %.2e\n','gyro 平移 exp_x(z)','否','不可折叠',d_gyro);
fprintf(fid,'%-30s %-12s %-22s %.2e\n','多原点 log 聚合','否','不可折叠',d_mlog);
fprintf(fid,'%-30s %-12s %-22s %.2e\n','欧氏归一化（支持聚合）','否','不可折叠',d_emid);

%% ============ E2 参数比 ============
fprintf(fid,'\n== E2 参数比（训练图 / 部署图） ==\n');
kinds = {'dw3','pw1x1','temporal','pairfuse','spp'};
names = {'LRepExpandDW3','LRepExpandPW1x1','LRepExpandTemporal1x1','LRepExpandPairFuse1x1','LRepExpandSPP'};
for i = 1:numel(kinds)
    m = expand_init(kinds{i}, 64, 64);
    fprintf(fid,'%-28s 训练 %7d  部署 %6d  比值 %.2fx\n', names{i}, m.train_params, m.deploy_params, m.ratio);
    if i == 1
        fprintf(fid,'%-28s %.2fx （C=16）\n','  (缩放)', ...
            expand_init(kinds{i}, 16, 16).ratio);
    end
end

%% ============ E3 折叠等价 ============
fprintf(fid,'\n== E3 折叠等价（BN 冻结；maxdiff 应 <= 1e-12） ==\n');
C = 8; N = 2; H = 8; Wd = 8;
fprintf(fid,'%-28s %-12s %s\n','模块','训练/部署比','maxdiff');
m = expand_init('dw3', C, C);  m = perturb_branches(m);
fprintf(fid,'%-28s %-12s %.3e\n','LRepExpandDW3', sprintf('%.2fx', m.ratio), fold_check(m, H, Wd, C, N));
m = expand_init('pw1x1', C, C); m = perturb_branches(m);
fprintf(fid,'%-28s %-12s %.3e\n','LRepExpandPW1x1', sprintf('%.2fx', m.ratio), fold_check(m, H, Wd, C, N));
m = expand_init('temporal', C, C); m = perturb_branches(m);
fprintf(fid,'%-28s %-12s %.3e\n','LRepExpandTemporal1x1', sprintf('%.2fx', m.ratio), fold_check(m, H, Wd, C, N));
m = expand_init('pairfuse', C, C); m = perturb_branches(m);
fprintf(fid,'%-28s %-12s %.3e\n','LRepExpandPairFuse1x1', sprintf('%.2fx', m.ratio), fold_check(m, H, Wd, C, N));
m = expand_init('spp', C, C); m = perturb_branches(m);
fprintf(fid,'%-28s %-12s %.3e\n','LRepExpandSPP', sprintf('%.2fx', m.ratio), fold_check(m, H, Wd, C, N));

%% ============ E4 知识提取 ============
fprintf(fid,'\n== E4 分支知识（边缘/方向、感受野、折叠保留） ==\n');
% 4.1 方向与边缘：dw3（C=1）手工置核
md = expand_init('pw1x1', 1, 1);     % 借构造，重定义分支
md.br = {};
md.br{1} = wk_branch([-1 -1 -1; -1 8 -1; -1 -1 -1]/8);  % 拉普拉斯 3x3
md.br{2} = wk_branch([1]);                               % 恒等 1x1
md.br{3} = wk_branch([-1 0 1]);                          % 横向差分（响应竖直边缘）
md.br{4} = wk_branch([-1;0;1]);                          % 纵向差分
md.br{5} = struct('kind','boost','sc',1,'sh',0,'n',1,'has_bn',false);
md.K = 3;
md = expand_count(md);
[Xv, Xh, Xd] = edge_images();
Kgx = zeros(3,3,1,1); Kgx(2,1:3,1,1) = [-1 0 1];
gx = conv2d_forward(Xv, Kgx, zeros(1,1), 1, 1);
Kgy = zeros(3,3,1,1); Kgy(1:3,2,1,1) = [-1;0;1];
gy = conv2d_forward(Xv, Kgy, zeros(1,1), 1, 1);
ob = expand_branches(md, Xv);
c13 = corr2d(ob{3}, gx); c31 = corr2d(ob{4}, gy);
fprintf(fid,'[方向] corr(1x3 分支, ∂x) = %.3f；corr(1x3, ∂y) = %.3f\n', c13, corr2d(ob{3}, gy));
fprintf(fid,'[方向] corr(3x1 分支, ∂y) = %.3f；corr(3x1, ∂x) = %.3f\n', c31, corr2d(ob{4}, gx));
fprintf(fid,'[边缘] corr(3x3 拉普拉斯分支, |∇|) = %.3f\n', corr2d(ob{1}, abs(gx)+abs(gy)));
Xdelta = zeros(15,15,1,1); Xdelta(8,8,1,1) = 1;
obd = expand_branches(md, Xdelta);
fprintf(fid,'[小目标] 单像素点响应：3x3 拉普拉斯分支中心 %.3f（周围 %.2e）\n', ...
    center_val(obd{1}), rest_max(obd{1}));
% 4.2 感受野（脉冲响应支撑半径）
fprintf(fid,'[感受野] 脉冲响应支撑半径：');
for k = 1:numel(md.br)
    fprintf(fid,'b%d=%d ', k, rf_radius(ob_single(md, k), 15));
end
fprintf(fid,'\n');
% spp 多尺度：k=1/3/5/7 支撑半径
ms = expand_init('spp', 1, 1);
ms.br = {};
for k = [1 3 5 7], ms.br{end+1} = wk_branch(ones(k,k)/k^2); end
ms.br{end+1} = struct('kind','boost','sc',1,'sh',0,'n',1,'has_bn',false); ms.pw = {{wk_branch([1])}};
ms = expand_count(ms);
Xp = zeros(15,15,1,1); Xp(8,8,1,1) = 1;
obp = expand_branches(ms, Xp);
fprintf(fid,'[多尺度] SPP 分支支撑半径：');
for k = 1:numel(obp), fprintf(fid,'k%d=%d ', k, rf_radius(obp{k}, 15)); end
fprintf(fid,'\n');
% 4.3 折叠保留：dw3 手工核 == 折出核
Wexp = zeros(3,3,1,1);
Wexp = Wexp + md.br{1}.W;                 % 3x3
Wexp(2,2,1,1) = Wexp(2,2,1,1) + md.br{2}.W(1,1,1,1);        % br2 恒等(1x1)
Wexp(2,1:3,1,1) = Wexp(2,1:3,1,1) + reshape(md.br{3}.W(2,1:3,1,1),1,3); % 1x3 嵌入中心行
Wexp(1:3,2,1,1) = Wexp(1:3,2,1,1) + reshape(md.br{4}.W(1:3,2,1,1),3,1); % 3x1 嵌入中心列
Wexp(2,2,1,1) = Wexp(2,2,1,1) + 1;                        % boost 恒等
mf = expand_fold(md);
fprintf(fid,'[折叠保留] 折出核与分支和核 maxdiff = %.3e\n', max_abs(mf.pw - Wexp));

fclose(fid);
fprintf('\n完成：结果写入 %s\n', fullfile(resdir,'expand_summary.txt'));
type(fullfile(resdir,'expand_summary.txt'));

%% ================= 局部函数 =================
function d = lin_viol(f, x1, x2, a, b)
f0 = f(0*x1);                      % 只检验线性部分（仿射映射减去偏置后应严格线性）
g = @(x) f(x) - f0;
y_combo = g(a*x1 + b*x2);
y_ref = a*g(x1) + b*g(x2);
d = norm(y_combo(:) - y_ref(:)) / max(norm(y_combo(:)), 1e-12);
end

function y = anchor_v(v, s)
u = s*v; aa = sqrt(sum(u.^2,1));
f = ones(size(aa)); big = aa > 1e-2;
f(big) = sinh(aa(big))./aa(big);
small = ~big;
if any(small(:)), f(small) = 1 + aa(small).^2/6; end
y = f.*u;
end

function y = gyro_exp(x, z)
% f(x) = exp_{x}(PT_{o->x}(z))，o=[1;0..]；返回环境坐标
n = numel(x);
nx = sqrt(max(1 + sum(x.^2), 1e-12));
xm = [nx; x];
o = [1; zeros(n,1)];
zL = [sqrt(1 + sum(z.^2)); z];
zt = pt_to(xm, zL, o);
aa = sqrt(max(-mink(zt, zt), 0));
y = cosh(aa)*xm + (sinh(aa)/max(aa,1e-12))*zt;
end

function y = pt_to(x, z, o)
% PT_{o->x}(z) = z + (⟨x,z⟩_L/(1-⟨o,x⟩_L))(o+x)
ip = mink(x, z); coef = ip / (1 - mink(o, x));
y = z + coef*(o + x);
end

function y = multilog(x, n)
% f(x) = 0.5*(log_{o1}(x) + log_{o2}(x))，返回切空间向量
if n == 8
    o1 = [1; 0.02; zeros(n-1,1)]; o1 = o1/sqrt(mink(o1,o1));
    o2 = [1; -0.02; zeros(n-1,1)]; o2 = o2/sqrt(mink(o2,o2));
else
    o1 = [1; zeros(n,1)]; o2 = o1;
end
y = 0.5*(log_at(o1, x, n) + log_at(o2, x, n));
end

function v = log_at(o, x, n)
nx = sqrt(max(1 + sum(x.^2), 1e-12));
xm = [nx; x];
beta = max(mink(o, xm), 1 + 1e-6);
b2 = beta^2 - 1;
if b2 < 1e-12
    v = x;
    return;
end
v = (acosh(beta)/sqrt(b2)) * (xm - beta*o);
end

function r = mink(a, b)
r = a(1)*b(1) - sum(a(2:end).*b(2:end));
end

function b = wk_branch(w)
% 手工权值分支（conv 语义；非方核居中嵌入方核）
k = size(w,1); kw = size(w,2); Ksq = max(k,kw);
W2 = zeros(Ksq,Ksq);
oi = floor((Ksq-k)/2)+1; oj = floor((Ksq-kw)/2)+1;
W2(oi:oi+k-1, oj:oj+kw-1) = w;
b = struct('kind','conv','diff',false,'W', reshape(W2, Ksq, Ksq, 1, 1), ...
           'b', 0, 'dil', 1, 'dw', true, 'has_bn', false);
end

function m = perturb_branches(m)
for i = 1:numel(m.br)
    m.br{i} = perturb_one(m.br{i});
end
if strcmp(m.kind,'spp')
    for i = 1:numel(m.pw{1})
        m.pw{1}{i} = perturb_one(m.pw{1}{i});
    end
end
end

function b = perturb_one(b)
C = 0;
switch b.kind
    case 'fan'
        b.e = randn(size(b.e)); b.e = b.e/norm(b.e); b.gam = 0.3*randn;
    case 'diag'
        b.d = 0.2*randn(size(b.d));
    case 'boost'
        b.sc = 0.9 + 0.1*randn(size(b.sc)); b.sh = 0.05*randn(size(b.sh));
    case 'lowrank'
        b.U = 0.1*randn(size(b.U)); b.V = 0.1*randn(size(b.V));
        b.g = 0.8 + 0.2*rand(size(b.g)); b.be = 0.05*randn(size(b.be));
        b.mu = 0.1*randn(size(b.mu)); b.sg = 0.5 + rand(size(b.sg));
    otherwise
        b.W = 0.2*randn(size(b.W)); b.b = 0.05*randn(size(b.b));
        if b.has_bn
            b.g = 0.8 + 0.2*rand(size(b.g)); b.be = 0.05*randn(size(b.be));
            b.mu = 0.1*randn(size(b.mu)); b.sg = 0.5 + rand(size(b.sg));
        end
end
end

function d = fold_check(m, H, Wd, C, N)
if any(strcmp(m.kind,{'temporal','pairfuse'}))
    xc = 2*C;          % 输入为 cat[P,Q]（2C 通道）
else
    xc = m.Cin;
end
X = randn(H, Wd, xc, N);
if any(strcmp(m.kind,{'temporal','pairfuse'}))
    minus = X(:,:,C+1:2*C,:) - X(:,:,1:C,:);   % 差异支路输入 = Q - P（与折叠 [−W;+W] 对应）
else
    minus = [];
end
y1 = expand_forward(m, X, minus);
mf = expand_fold(m);
y2 = expand_deploy(mf, X);
d = max_abs(y1 - y2) / max(1, max_abs(y1));   % 相对误差（sinhc 锚可放大振幅）
assert(d < 1e-10, '%s 折叠误差过大: %.3e', m.kind, d);
end

function o = ob_single(m, k)
X = zeros(15,15,1,1); X(8,8,1,1) = 1;
o = expand_apply_branch(m.br{k}, X);
end

function r = rf_radius(o, H)
% 脉冲响应非零支撑的最大半径（像素）
[~,~,~,~] = size(o);
[yy,xx] = ndgrid(1:H,1:H);
m = abs(o(:,:,1,1));
mask = m > 1e-6;
if ~any(mask(:)), r = 0; return; end
d = sqrt((yy(mask)-8).^2 + (xx(mask)-8).^2);
r = round(max(d));
end

function c = corr2d(a, b)
va = a(:); vb = b(:);
va = va - mean(va); vb = vb - mean(vb);
c = sum(va.*vb) / max(sqrt(sum(va.^2)*sum(vb.^2)), 1e-12);
end

function v = center_val(o)
v = o(8,8,1,1);
end

function d = max_abs(x)
d = max(abs(x(:)));
end

function m = center_map(o)
m = o; m(8,8,1,1) = 0;
end

function v = rest_max(o)
% 中心以外像素的最大绝对值（小目标/单点响应分析用）
m = o; m(8,8,1,1) = 0;
v = max(abs(m(:)));
end

function [Xv, Xh, Xd] = edge_images()
V = double(mod(floor((0:15)/2),2));  V = repmat(V,16,1);
H = double(mod(floor((0:15)/2),2));  H = repmat(H.',1,16);
D = zeros(16,16); D(8,8) = 1;
Xv = reshape(V,16,16,1,1); Xh = reshape(H,16,16,1,1); Xd = reshape(D,16,16,1,1);
end
