function P = avgpool_same(X, k, pad)
% 均值池化（同尺寸输出；count_include_pad=True 语义，越界按 0 计）
% 等价于 kernel 全 1/k^2 的卷积
[H,W,C,N] = size(X);
P = zeros(H,W,C,N);
for nb = 1:N
    for ci = 1:C
        for i = 1:H
            for j = 1:W
                acc = 0;
                for u = 1:k
                    for v = 1:k
                        ii = i + (u-1) - pad; jj = j + (v-1) - pad;
                        if ii>=1 && ii<=H && jj>=1 && jj<=W
                            acc = acc + X(ii,jj,ci,nb);
                        end
                    end
                end
                P(i,j,ci,nb) = acc/(k*k);
            end
        end
    end
end
end
