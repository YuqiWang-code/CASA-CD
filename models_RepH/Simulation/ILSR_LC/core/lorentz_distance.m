function D = lorentz_distance(X, Y)
% LORENTZ_DISTANCE  Geodesic distance d_H = acosh(<X,Y>_J) for (d+1) x N arrays.
%   Uses the stable form 2*asinh(sqrt((u-1)/2)) near zero; reports the real
%   distance, not the chord surrogate.
u = X(1,:).*Y(1,:) - sum(X(2:end,:).*Y(2:end,:),1);
u = max(u, 1);
D = 2*asinh(sqrt((u-1)/2));
end
