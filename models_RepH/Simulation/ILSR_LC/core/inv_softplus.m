function x = inv_softplus(y)
% INV_SOFTPLUS  Inverse of softplus for y>0: log(expm1(y)), stable.
if any(y <= 0)
    error('LC:InvSoftplus','inv_softplus requires strictly positive inputs.');
end
x = zeros(size(y));
small = y < 20;
x(small) = log(expm1(y(small)));
x(~small) = y(~small) + log1p(-exp(-y(~small)));
end
