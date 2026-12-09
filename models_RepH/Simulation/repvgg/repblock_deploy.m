function y = repblock_deploy(Wbar, bbar, x, c)
% LRepVGG 部署期前向：y = exp_o(Wbar z + bbar), z = log_o(x)
z = log_lorentz(x, c);
y = exp_lorentz(Wbar*z + bbar, c);
end
