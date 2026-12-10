function [Ls, parts] = ilsr_build(P)
% ILSR_BUILD  Instantiate the branch matrices of an ILSR configuration.
%   P.kind : cellstr, entries 'I' (identity), 'BR' (boost * rotation),
%            'RB' (rotation * boost)
%   P.b    : cell of boost vectors (kept empty for 'I')
%   P.raw  : cell of Cayley parameter vectors (kept empty for 'I')
%   P.m    : ambient dimension d + 1
%   Ls     : cell of (m x m) Lorentz matrices
%   parts  : cached factors used by the analytic backward pass
K = numel(P.kind);
Ls = cell(1, K);
parts = cell(1, K);
for i = 1:K
    switch P.kind{i}
        case 'I'
            ref = eye(P.m);
            if isfield(P, 'dtype')
                ref = cast(ref, P.dtype);
            end
            Ls{i} = ref;
            parts{i} = struct();
        case 'BR'
            [B, dB] = lorentz_boost(P.b{i});
            [U, C]  = rotation_cayley(P.raw{i});
            R = lorentz_rotation(U);
            Ls{i} = B * R;
            parts{i} = struct('B', B, 'R', R, 'C', C, 'dB', dB);
        case 'RB'
            [B, dB] = lorentz_boost(P.b{i});
            [U, C]  = rotation_cayley(P.raw{i});
            R = lorentz_rotation(U);
            Ls{i} = R * B;
            parts{i} = struct('B', B, 'R', R, 'C', C, 'dB', dB);
        otherwise
            error('ilsr_build:kind', 'Unknown branch kind "%s".', P.kind{i});
    end
end
end
