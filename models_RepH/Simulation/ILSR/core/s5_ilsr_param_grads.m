function [graw, gb] = s5_ilsr_param_grads(G, X, gS, w, R, B)
% S5_ILSR_PARAM_GRADS  Gradients through the shared Cayley rotation / boost.
%   Branches: 1 = I, 2 = R, 3 = B, 4 = B*R.  R and B are shared.
[~, C] = rotation_cayley(G.params{1});
[~, dB] = lorentz_boost(G.params{2});
gX  = gS * X';
gBR = w(4) * gX;
gR  = w(2) * gX + B' * gBR;      % R appears in branch 2 and inside B*R
graw = cayley_backward(C, gR(2:end, 2:end));
gB  = w(3) * gX + gBR * R';      % B appears in branch 3 and inside B*R
gb  = boost_backward(gB, G.params{2}, dB);
end
