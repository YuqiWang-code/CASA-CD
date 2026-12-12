function [y, v] = expand_forward(m, X, minus, opt)
% 训练图前向（BN 冻结语义，与部署折叠逐位对应）
% X     : (H,W,Cin,N) 输入（temporal/pairfuse 时为拼接 [P,Q]，Cin=2C）
% minus : temporal/pairfuse 的差异支路输入 (H,W,C,N)（Q-P 或 H-L）
% opt   : .residual (spp 残差, 默认 true)
if nargin < 3, minus = []; end
if nargin < 4, opt = struct(); end
if ~isfield(opt,'residual'), opt.residual = true; end
v = aggregate(m, X, minus);
y = anchor(v, m.s);
if strcmp(m.kind,'spp')
    V2 = zeros(size(X,1), size(X,2), m.Cin, size(X,4));
    for i = 1:numel(m.pw{1})
        V2 = V2 + expand_apply_branch(m.pw{1}{i}, y);
    end
    y = anchor(V2, m.s);
    if opt.residual
        y = y + X;
    end
end
end

function v = aggregate(m, X, minus)
v = zeros(size(X,1), size(X,2), m.Cout, size(X,4));
for i = 1:numel(m.br)
    v = v + expand_apply_branch(m.br{i}, X, minus);
end
end

function y = anchor(v, s)
u = s*v;
a = sqrt(sum(u.^2, 3) + 1e-30);
f = ones(size(a));
big = a > 1e-2;
f(big) = sinh(a(big))./a(big);
small = ~big;
if any(small(:))
    aa = a(small);
    f(small) = 1 + aa.^2/6;
end
y = bsxfun(@times, f, u);
end
