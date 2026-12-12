function u = expand_apply_branch(b, X, minus)
% 应用单个训练图分支（切空间线性件）；供 expand_forward / expand_branches 复用
if nargin < 3, minus = []; end
[H,W,~,~] = size(X);
switch b.kind
    case 'boost'
        if isfield(b,'Wb')
            u = boost2_apply(b, X);
        else
            n = numel(b.sc);
            u = bsxfun(@times, reshape(b.sc,1,1,n,1), X) + reshape(b.sh,1,1,n,1);
        end
    case 'fan'
        n = numel(b.e);
        proj = sum(bsxfun(@times, X, reshape(b.e,1,1,n,1)), 3);
        u = b.gam*bsxfun(@times, proj, reshape(b.e,1,1,n,1));
    case 'diag'
        u = bsxfun(@times, reshape(b.d,1,1,numel(b.d),1), X);
    case 'lowrank'
        t = apply_conv1x1(X, V_kernel(b.V));
        u = apply_conv1x1(t, U_kernel(b.U));
        u = fold_bn(u, b);
    otherwise
        if b.diff
            src = minus;
        else
            src = X;
        end
        if b.dw
            u = dw_forward(src, b);
        else
            u = conv2d_forward(src, b.W, zeros(1,size(b.W,4)), floor(size(b.W,1)/2)*b.dil, b.dil);
            u = u + reshape(b.b, 1,1,numel(b.b),1);
        end
        if b.has_bn
            u = fold_bn(u, b);
        end
end
end

function u = boost2_apply(b, X)
% 投影提升：u(co) = cosh(xi(co)) * (Wb x)(co) + sinh(xi(co))（输出维度 Cout）
[H,W,nch,N] = size(X);
cout = size(b.Wb,1);
u = zeros(H,W,cout,N);
Xm = reshape(X, H*W, nch, N);
chx = cosh(b.xi(:)); shx = sinh(b.xi(:));
for n = 1:N
    Um = Xm(:,:,n) * b.Wb.';
    Um = Um .* chx.';
    um = Um + shx.';
    u(:,:,:,n) = reshape(um, H, W, cout);
end
end

function u = dw_forward(X, b)
C = size(X,3); N = size(X,4);
k = size(b.W,1);
u = zeros(size(X,1), size(X,2), C, N);
for co = 1:C
    wk = reshape(b.W(:,:,1,min(co,size(b.W,4))), k, k, 1, 1);  % 逐通道核
    u(:,:,co,:) = conv2d_forward(X(:,:,co,:), wk, b.b(min(co,end)), ...
                                 floor(k/2)*b.dil, b.dil);
end
end

function y = apply_conv1x1(X, kern)
y = conv2d_forward(X, kern, zeros(1,size(kern,4)), 0, 1);
end

function k = V_kernel(V)
[r,cin] = size(V);
k = zeros(1,1,cin,r);
k(1,1,:,:) = V.';
end

function k = U_kernel(U)
[cin,r] = size(U);
k = zeros(1,1,r,cin);
k(1,1,:,:) = U.';
end

function y = fold_bn(u, b)
t = b.g ./ sqrt(b.sg.^2 + 1e-5);
y = bsxfun(@times, reshape(t,1,1,numel(t),1), u) ...
    - reshape(t.*b.mu,1,1,numel(t),1) ...
    + reshape(b.be,1,1,numel(b.be),1);
end
