function [loss, grads] = s5_group_loss(G, X, Y)
% S5_GROUP_LOSS  Coordinate MSE on the hyperboloid + analytic gradients.
[Yh, S] = s5_group_forward(G, X);
N = size(X, 2);
if G.euclid
    Df = Yh - Y(2:end, :);
    loss = mean(sum(Df.^2, 1));
    gY = 2 * Df / N;
    gS = [zeros(1, N, 'like', gY); gY];
else
    Df = Yh - Y;
    loss = mean(sum(Df.^2, 1));
    gY = 2 * Df / N;
    gS = normalize_backward(S, gY);
end
grads = s5_group_backward(G, X, gS);
end
