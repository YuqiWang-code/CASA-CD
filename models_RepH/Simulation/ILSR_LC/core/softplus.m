function y = softplus(x)
% SOFTPLUS  Numerically stable log(1+exp(x)) = max(x,0) + log1p(exp(-|x|)).
y = max(x,0) + log1p(exp(-abs(x)));
end
