function Y = geodesic_reflect(X)
% GEODESIC_REFLECT  Reflection about the origin O: R = diag(1,-I_d).
%   Y = (t, -z).  Legal hyperbolic isometry; no Exp/Log needed.
Y = X;
Y(2:end,:,:) = -Y(2:end,:,:);
end
