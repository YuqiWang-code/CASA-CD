function Y = boost_point(X, v)
% BOOST_POINT  Apply a Lorentz boost with spatial rapidity vector v to X.
%   B = [[cosh a, sinh a u'],[sinh a u, I + (cosh a-1) u u']], a=||v||, u=v/a.
%   X : (d+1) x N.  Legal hyperbolic isometry (B' J B = J).
d = size(X,1) - 1;
a = norm(v);
if a == 0, Y = X; return; end
u = v(:) / a;
t = X(1,:);
Z = X(2:end,:);
c = cosh(a); s = sinh(a);
tp = c*t + s*(u' * Z);
Zp = s*t .* u + Z + (c-1) * (u' * Z) .* u;
Y = [tp; Zp];
end
