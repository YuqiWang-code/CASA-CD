function [Wt, bt] = fold_bn(W, b, bn)
% 切空间 BN 折叠：u = W z + b;  v = gamma.*(u-mu)./sigma + beta
%   等价为 v = Wt z + bt，其中
%   Wt = diag(gamma./sigma) * W
%   bt = (gamma./sigma).*b + beta - gamma.*mu./sigma
gam = bn.gamma(:); sig = bn.sigma(:); mu = bn.mu(:); bet = bn.beta(:);
scale = gam ./ sig;
Wt = scale .* W;                          % 逐行缩放（每个输出通道）
bt = scale .* b + bet - gam .* mu ./ sig;
end
