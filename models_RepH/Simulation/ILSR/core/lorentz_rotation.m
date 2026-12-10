function R = lorentz_rotation(U)
% LORENTZ_ROTATION  Embed a spatial rotation into the Lorentz group.
%   R = blkdiag(1, U).  It fixes the time axis, hence preserves geodesic
%   radius from the origin and every pairwise distance.
R = blkdiag(1, U);
end
