function [uh, mu, sg] = bn_map(u, g, be)
% 批统计 BN（统计量取 H×W×N 全批量，torch 语义）
% u: (H,W,C,N), g/be: (1,C) 逐输出通道
[H,W,C,N] = size(u);
uh = zeros(H,W,C,N); mu = zeros(1,C); sg = zeros(1,C);
for co = 1:C
    uc = u(:,:,co,:);
    m = mean(uc(:)); s = std(uc(:),0);
    mu(co) = m; sg(co) = s;
    uh(:,:,co,:) = g(co)*(uc-m)/s + be(co);
end
end
