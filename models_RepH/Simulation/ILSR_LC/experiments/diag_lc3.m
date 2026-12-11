addpath(genpath('..'));
d=8; H=32; W=32; rng(2024);
z=0.15*randn(d,H,W); z(:,:,1:16)=z(:,:,1:16)+0.6*[1;zeros(d-1,1)];
X=lorentz_lift(reshape(z,d,H*W));
prm.theta_c=inv_softplus(0.025*ones(3,3)); prm.theta_c(2,2)=inv_softplus(0.30);
prm.theta_h=inv_softplus(0.025*[1 1]); prm.theta_v=inv_softplus(0.025*[1 1]); prm.theta_i=inv_softplus(0.30);
co=lc_coefficients(prm);
[Y,~,br,ms,S]=lc_forward_expanded(X,co);
fprintf('sizes: br1 %s br2 %s br3 %s br4 %s\n', mat2str(size(br{1})), mat2str(size(br{2})), mat2str(size(br{3})), mat2str(size(br{4})));
disp([co.h; co.v]);
SH=zeros(size(X));
for s=[-1,1], SH = SH + co.h((s+1)/2+1)*(X+geodesic_reflect(replicate_shift(X,0,s))); end
fprintf('max|SH|=%.3e  max|br2-SH|? br2(2:end) max=%.3e\n', max(abs(SH(:))), max(max(abs(br{2}(2:end,:)))));
rhoH = atanh(vecnorm(br{2}(2:end,:),2,1)./br{2}(1,:));
fprintf('rhoH max=%.3e mean=%.3e; unique count=%d\n', max(rhoH), mean(rhoH), numel(unique(rhoH(:))));
fprintf('min br2(1,:)=%.3e\n', min(br{2}(1,:)));
% compare br2 against Slist{2}/m
S2=S{2}; m2=ms{2};
fprintf('max|br2*S? max|br2(1,:).*m2 - S2(1,:)|=%.3e\n', max(abs(br{2}(1,:).*m2(:) - S2(1,:))));
