function P = ilsr_init_params(d, kinds, stream, scale, dtype)
% ILSR_INIT_PARAMS  Initialise an ILSR-4 style configuration near the identity.
%   d      : intrinsic dimension
%   kinds  : cellstr of branch kinds, entry 1 is normally 'I'
%   stream : RandStream
%   scale  : upper bound for ||b|| and for rotation angles (default 0.05)
%   dtype  : 'double' (default) or 'single'
% Branches are near the identity but not exactly identity, so their gradients
% differ from the first step on; the fusion weights start with the identity
% branch dominant but the geometric branches are not zero-weighted.
if nargin < 4 || isempty(scale)
    scale = 0.05;
end
if nargin < 5 || isempty(dtype)
    dtype = 'double';
end
if nargin < 3 || isempty(stream)
    stream = RandStream('mt19937ar', 'Seed', 2334);
end
P.m = d + 1;
P.dtype = dtype;
P.kind = kinds;
K = numel(kinds);
P.b = cell(1, K);
P.raw = cell(1, K);
nraw = d * (d - 1) / 2;
for i = 1:K
    switch kinds{i}
        case 'I'
            P.b{i} = [];
            P.raw{i} = [];
        otherwise
            % random rapidity magnitude in [scale/3, scale] with random direction
            dir = randn(stream, d, 1);
            dir = dir / max(norm(dir), realmin);
            bmag = scale * (1/3 + (2/3) * rand(stream));
            P.b{i} = cast(bmag * dir, dtype);
            P.raw{i} = cast(scale * (2 * rand(stream, nraw, 1) - 1), dtype);
    end
end
% fusion logits: identity dominant, others equal and non-zero
alpha = zeros(K, 1, dtype);
alpha(1) = 1.0;
alpha(2:end) = 0.25;
P.alpha = alpha;
end
