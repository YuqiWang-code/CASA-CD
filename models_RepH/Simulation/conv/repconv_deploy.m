function fw = repconv_deploy(Z, Wbar, bbar, c)
% 部署态前向：单个 5x5 稠密卷积（pad=2, dil=1）+ 逐像素 exp_o
[H,W,Cin,N] = size(Z);
Cout = size(Wbar,4);
v = conv2d_forward(Z, Wbar, bbar, 2, 1);
y = zeros(H,W,Cout+1,N);
for nb = 1:N
    for i = 1:H
        for j = 1:W
            y(i,j,:,nb) = exp_lorentz(squeeze(v(i,j,:,nb)), c);
        end
    end
end
fw = struct('v',v,'y',y);
end
