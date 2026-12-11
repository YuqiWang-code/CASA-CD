function [Y, Yraw, branches, masses, Slist] = lc_forward_expanded(X, co, opts)
% LC_FORWARD_EXPANDED  Four-branch Lorentz operator (training-time structure).
%   X        : (d+1) x H x W, valid future-timelike points
%   co       : coefficients from lc_coefficients (non-negative)
%   opts     : .skip {c,h,v,i} flags to disable branches (default false)
% Returns
%   Y        : fused output,  N(sum_b m_b Y_b)
%   Yraw     : N(S_C+S_H+S_V+S_I)  (un-normalized branch sum)
%   branches : {Y_C,Y_H,Y_V,Y_I}  normalized branch points (empty if skipped)
%   masses   : {m_C,m_H,m_V,m_I}
%   Slist    : {S_C,S_H,S_V,S_I}  raw branch sums
if nargin < 3, opts = struct(); end
skip = @(f) isfield(opts,'skip') && isfield(opts.skip,f) && opts.skip.(f);
SC = zeros(size(X),'like',X);
if ~skip('c')
    for dy = -1:1
        for dx = -1:1
            SC = SC + co.c(dy+2,dx+2) .* replicate_shift(X,dy,dx);
        end
    end
end
SH = zeros(size(X),'like',X);
if ~skip('h')
    for s = [-1,1]
        SH = SH + co.h((s+1)/2+1) .* (X + geodesic_reflect(replicate_shift(X,0,s)));
    end
end
SV = zeros(size(X),'like',X);
if ~skip('v')
    for s = [-1,1]
        SV = SV + co.v((s+1)/2+1) .* (X + geodesic_reflect(replicate_shift(X,s,0)));
    end
end
SI = zeros(size(X),'like',X);
if ~skip('i')
    SI = co.i .* X;
end
Slist = {SC,SH,SV,SI};
branches = cell(1,4); masses = cell(1,4);
S = zeros(size(X),'like',X);
for j = 1:4
    if all(Slist{j}(:)==0), branches{j} = []; masses{j} = []; continue; end
    [branches{j}, masses{j}] = lorentz_normalize_checked(Slist{j});
    S = S + masses{j} .* branches{j};
end
Y = lorentz_normalize_checked(S);
Yraw = lorentz_normalize_checked(SC+SH+SV+SI);
end
