function dC = center_diff(t, z, dt, dz)
% CENTER_DIFF  Directional derivative of C(t,z) = [t,-z';-z,I+z*z'/(1+t)].
%   (t,z) are the coordinates of the (possibly partially) centred point.
z = z(:);
dz = dz(:);
d = numel(z);
dC = zeros(1 + d, 1 + d, 'like', z);
dC(1, 1) = dt;
dC(1, 2:end) = -dz.';
dC(2:end, 1) = -dz;
dC(2:end, 2:end) = (dz * z.' + z * dz.') / (1 + t) - (z * z.') * dt / (1 + t) ^ 2;
end
