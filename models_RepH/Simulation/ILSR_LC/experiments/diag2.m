addpath(genpath('..'));
d=8; H=32; W=32; rng(2024);
z=0.15*randn(d,H,W); z(:,:,1:16)=z(:,:,1:16)+0.6*[1;zeros(d-1,1)];
X=lorentz_lift(reshape(z,d,H,W));
co=lc_coefficients(struct('theta_c',inv_softplus(0.025*ones(3,3)),'theta_h',inv_softplus(0.025*[1 1]),'theta_v',inv_softplus(0.025*[1 1]),'theta_i',inv_softplus(0.3)));
SH=zeros(size(X)); SV=zeros(size(X));
for s=[-1,1]
  SH=SH+co.h((s+1)/2+1)*(X+geodesic_reflect(replicate_shift(X,0,s)));
  SV=SV+co.v((s+1)/2+1)*(X+geodesic_reflect(replicate_shift(X,s,0)));
end
fprintf('pixel (16,8): |zSH|=%.3e |zSV|=%.3e\n', norm(SH(2:end,16,8)), norm(SV(2:end,16,8)));
fprintf('pixel (16,20): |zSH|=%.3e |zSV|=%.3e\n', norm(SH(2:end,16,20)), norm(SV(2:end,16,20)));
fprintf('mean |zSH| left=%.3e  mean |zSV| left=%.3e\n', mean(vecnorm(SH(2:end,:,1:16),2,1),'all'), mean(vecnorm(SV(2:end,:,1:16),2,1),'all'));
