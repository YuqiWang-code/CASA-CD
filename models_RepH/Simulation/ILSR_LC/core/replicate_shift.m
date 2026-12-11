function Y = replicate_shift(X, dy, dx)
% REPLICATE_SHIFT  Spatial shift with replicate padding.
%   X : (d+1) x H x W.  Y(p) = X(p + (dy,dx)), edges replicated.
H = size(X,2); W = size(X,3);
iy = max(1, min(H, (1:H) + dy));
ix = max(1, min(W, (1:W) + dx));
Y = X(:, iy, ix);
end
