function [Y, S] = s5_group_forward(G, X)
% S5_GROUP_FORWARD  Deployed forward: normalize the pre-map output.
S = s5_group_pre(G, X);
if G.euclid
    Y = S(2:end, :);          % Euclidean arms live in the spatial chart
else
    Y = lorentz_normalize(S);
end
end
