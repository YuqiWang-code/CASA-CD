function y = expand_deploy(mf, X, opt)
% 部署图前向：单卷积（折叠核）+ 同一 sinhc 锚
% mf : expand_fold 输出；X: (H,W,Cin,N)（temporal/pairfuse 为 cat[P,Q]）
if nargin < 3, opt = struct(); end
if ~isfield(opt,'residual'), opt.residual = true; end
if strcmp(mf.kind,'spp')
    u = conv2d_forward(X, mf.dw, mf.dw_b, 3, 1);     % DW 7x7（稠密对角表示）
    w = anchor(u, mf.s);
    v = conv2d_forward(w, mf.pw, mf.b, 0, 1);        % PW 1x1
    y = anchor(v, mf.s);
    if opt.residual, y = y + X; end
    return;
end
v = conv2d_forward(X, mf.pw, mf.b, floor(mf.K/2), 1);      % 折叠单核
y = anchor(v, mf.s);
end

% ---------- 双曲锚：y = sinhc(s|v|) * v ----------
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
