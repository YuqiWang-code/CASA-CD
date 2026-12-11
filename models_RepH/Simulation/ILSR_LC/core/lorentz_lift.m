function X = lorentz_lift(z)
% LORENTZ_LIFT  Lift Euclidean features z (d x H x W) to the Lorentz model.
%   X = (sqrt(1+||z||^2); z),  shape (d+1) x H x W.
d = size(z,1);
n2 = sum(z.^2, 1);
X = cat(1, sqrt(1+n2), z);
assert(size(X,1) == d+1);
end
