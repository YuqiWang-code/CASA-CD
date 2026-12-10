function L = s5_eval_group(G, X, Y)
% S5_EVAL_GROUP  Deterministic loss (no gradient).
[Yh, ~] = s5_group_forward(G, X);
if any(isnan(Yh(:)))
    L = inf;
    return;
end
if G.euclid
    L = mean(sum((Yh - Y(2:end, :)).^2, 1));
else
    L = mean(sum((Yh - Y).^2, 1));
end
end
