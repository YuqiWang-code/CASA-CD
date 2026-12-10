function X = lorentz_lift(z)
% LORENTZ_LIFT  Direct lift of Euclidean features into the Lorentz model.
%   z : d x N  (ordinary feature vectors)
%   X : (d+1) x N,  X = (sqrt(1 + ||z||^2); z)
% This is the lift used by HRA, not the exponential map at the origin.
n2 = sum(z.^2, 1);
X  = [sqrt(1 + n2); z];
end
