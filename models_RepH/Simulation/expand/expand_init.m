function m = expand_init(kind, Cin, Cout, opt)
% 初始化 LRepExpand 模块（训练图多分支，部署图单路；块内以原点切空间为锚）
% kind: 'dw3' | 'pw1x1' | 'temporal' | 'pairfuse' | 'spp'
% 前向约定：输入 z 视为原点切空间坐标；聚合 v = Σ分支(z)；输出
%   y_s = sinhc(s*|v|) * v  （洛伦兹指数的空间部，时间部隐式 = sqrt(1+|y_s|^2)）
% 部署：单卷积 + 同一 sinhc 锚，数学上与训练图严格等价（BN 冻结后折叠）。
if nargin < 4 || isempty(opt), opt = struct(); end
if ~isfield(opt,'rng'), opt.rng = 0; end
old = rng(); rng(opt.rng, 'twister');
C = Cin;
m = struct('kind', kind, 'Cin', Cin, 'Cout', Cout, 'br', {{}}, 's', 0.35, ...
           'K', 1, 'dil', 1);
switch kind
    case 'dw3'   % 深度可分离 3x3（部署核 3x3）：多尺度 + 定向 + 双曲提升
        m.K = 3;
        b1 = conv_branch(3, 3, 1, C, true,  false); b1.dw = true;   % 主支 3x3（逐通道核）
        b2 = conv_branch(1, 1, 1, C, true,  true ); b2.dw = true;   % 1x1（逐通道增益）
        b3 = conv_branch(1, 3, 1, C, true,  true ); b3.dw = true;   % 1x3 横向（逐通道）
        b4 = conv_branch(3, 1, 1, C, true,  true ); b4.dw = true;   % 3x1 纵向（逐通道）
        m.br{end+1} = b1; m.br{end+1} = b2; m.br{end+1} = b3; m.br{end+1} = b4;
        m.br{end+1} = boost_branch(1, C, true);                % cosh/sinh 恒等初值
    case 'pw1x1' % 1x1 稠密（部署核 1x1）：稠密 + 洛伦兹超平面 + 低秩 + 双曲提升
        m.K = 1;
        m.br{end+1} = conv_branch(1, 1, C, C, true,  false);   % 主支稠密
        m.br{end+1} = fan_branch(C);                           % 超平面法向 e（γ 初值 0）
        m.br{end+1} = fan_branch(C);                           % 第二个超平面法向
        m.br{end+1} = lowrank_branch(C, C, max(8, floor(C/2)));      % 低秩 UV^T（γ 初值 0）
        m.br{end+1} = boost_branch(1, C, true);                % 恒等初值
        m.br{end+1} = diag_branch(C);                          % 逐通道对角（初值 0）
    case 'temporal' % 跨时相 1x1（部署核 1x1，输入 2C -> 输出 Cout）
        m.K = 1;
        m.br{end+1} = conv_branch(1, 1, 2*C, Cout, true,  false); % 内容支路
        m.br{end+1} = const_branch(1, 1, C, Cout, true);          % 差异支路 (Q-P)，零初值
        m.br{end+1} = lowrank_branch(2*C, Cout, max(4, floor(Cout/2))); % 低秩支路
        bq = boost_branch(2, 2*C, false); bq.Wb = 0.05*randn(Cout, 2*C); bq.xi = zeros(Cout,1);
        m.br{end+1} = bq;                                         % 双曲提升（投影 + cosh/sinh，零初值）
    case 'pairfuse' % 跨尺度融合 1x1（部署核 1x1，输入 2C -> 输出 Cout）
        m.K = 1;
        m.br{end+1} = conv_branch(1, 1, 2*C, Cout, true,  false); % 内容支路
        m.br{end+1} = const_branch(1, 1, C, Cout, true);          % 差异支路 (H-L)，零初值
        m.br{end+1} = lowrank_branch(2*C, Cout, max(4, floor(Cout/2))); % 低秩支路
        bq = boost_branch(2, 2*C, false); bq.Wb = 0.05*randn(Cout, 2*C); bq.xi = zeros(Cout,1);
        m.br{end+1} = bq;                                         % 双曲提升（投影 + cosh/sinh，零初值）
    case 'spp'   % 空间金字塔（部署 = DW 7x7 + PW 1x1）
        m.K = 7; m.dil = 1;
        % DW 多尺度 1,3,5,7 + 膨胀 3(感受野 5)
        b1 = conv_branch(1, 1, 1, C, true,  true ); b1.dw = true;   % 1x1
        b2 = conv_branch(3, 3, 1, C, true,  true ); b2.dw = true;   % 3x3
        b3 = conv_branch(5, 5, 1, C, true,  true ); b3.dw = true;   % 5x5
        b4 = conv_branch(7, 7, 1, C, true,  false); b4.dw = true;   % 7x7 主支
        b5 = conv_branch(3, 3, 1, C, true,  true, 2); b5.dw = true; % 膨胀 3x3
        m.br{end+1} = b1; m.br{end+1} = b2; m.br{end+1} = b3; m.br{end+1} = b4; m.br{end+1} = b5;
        m.br{end+1} = boost_branch(1, C, true);                % 恒等初值
        % PW 支路（第二段）：2 稠密 + 2 低秩 + 2 法向 + 提升 + 对角
        m.pw = {{conv_branch(1,1,C,C,true,false), conv_branch(1,1,C,C,true,true), ...
                 lowrank_branch(C,C,max(8,floor(C/2))), lowrank_branch(C,C,max(8,floor(C/2))), ...
                 fan_branch(C), fan_branch(C), boost_branch(1,C,true), diag_branch(C)}};
    otherwise
        error('unknown kind %s', kind);
end
rng(old);
m = expand_count(m);
end

% ---------- 分支构造 ----------
function b = conv_branch(kin, kw, cin, cout, has_bn, zero, dil)
if nargin < 7, dil = 1; end
if nargin < 6, zero = false; end
b = struct();
b.kind = 'conv';
b.diff = false;
b.real_kin = kin; b.real_kw = kw;   % 真实核尺寸（非方核居中嵌入方核前）
if zero
    b.W = zeros(kin, kw, cin, cout);
else
    % 与 Conv2d 默认初始化同分布（kaiming_uniform_, a=sqrt(5)）：bound = 1/sqrt(fan_in)
    fan_in = kin*kw*cin;
    bound = 1/sqrt(fan_in);
    b.W = (2*bound)*rand(kin, kw, cin, cout) - bound;
end
% 非方核居中嵌入方核（卷积实现用标量对称 padding）
Ksq = max(kin, kw);
if kin ~= kw
    W2 = zeros(Ksq, Ksq, cin, cout);
    oi = floor((Ksq-kin)/2)+1; oj = floor((Ksq-kw)/2)+1;
    W2(oi:oi+kin-1, oj:oj+kw-1, :, :) = b.W;
    b.W = W2;
end
b.b = zeros(1, cout);
b.dil = dil;
b.dw = (cin == 1 && cout == 1);
b.has_bn = has_bn;
if has_bn
    if zero, b.g = zeros(1, cout); else b.g = ones(1, cout); end
    b.be = zeros(1, cout);
    b.mu = zeros(1, cout); b.sg = ones(1, cout);   % 冻结统计占位
end
end

function b = const_branch(kin, kw, cin, cout, has_bn)
% 作用于 (Q-P) 或 (H-L) 的差异分支，训练图多归一输入
b = conv_branch(kin, kw, cin, cout, has_bn, true);
b.diff = true;
end

function b = boost_branch(mode, n, identity_init)
% 双曲提升分支：v += cosh(xi)*z + sinh(xi)，逐通道（mode=1 输入 n 维）或
% 作用在拼接输入 2C 上（mode=2）；identity_init: xi=0 -> 恒等映射
b = struct('kind','boost','n',n,'sc',[],'sh',[],'has_bn',false);
if mode == 1
    if identity_init, b.sc = ones(n,1); else b.sc = zeros(n,1); end
else
    b.sc = zeros(n,1);
end
b.sh = zeros(n,1);
end

function b = fan_branch(C)
% 洛伦兹超平面法向：v += gam * (e^T z) * e = gam * e*e^T * z，gam 初值 0（关闭）
e = randn(C,1); b = struct('kind','fan','e',e/norm(e),'gam',0);
end

function b = lowrank_branch(cin, cout, r)
% v += BN(Wo z)，W = U*V（U(cout,r) V(r,cin)）；BN gamma 初值 0（关闭）
b = struct('kind','lowrank','U',0.05*randn(cout,r),'V',0.05*randn(r,cin), ...
           'has_bn',true,'g',zeros(1,cout),'be',zeros(1,cout), ...
           'mu',zeros(1,cout),'sg',ones(1,cout),'r',r);
end

function b = diag_branch(C)
b = struct('kind','diag','d',zeros(C,1));
end

