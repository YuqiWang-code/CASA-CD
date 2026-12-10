% RUN_ALL  Reproduce the ILSR simulation suite (S1 - S8) in order.
%   run_all           : all stages
%   run_all('math')   : S1-S4b only (math + numerics, ~10 min)
%   run_all('train')  : S5 (training controls, ~25 min)
%   run_all('task')   : S6 (retrieval, ~3 min)
%   run_all('deploy') : S7, S8 (neighborhood fold + cost, ~2 min)
% All results are written under results/ ; existing files are overwritten.
% MATLAB R2022a, no toolboxes required.
here = fileparts(mfilename('fullpath'));
cd(here);
addpath(genpath(here));

mode = 'all';
if nargin > 0 && ~isempty(varargin{1}), mode = varargin{1}; end

stages = {};
switch lower(mode)
    case 'all',   stages = {'s1_geometry_fold','s2_stability','s3_negative_controls', ...
                            's4_selectivity','s4b_theorem4','s5_train','s6_retrieval', ...
                            's7_conv_fold','s8_cost'};
    case 'math',  stages = {'s1_geometry_fold','s2_stability','s3_negative_controls', ...
                            's4_selectivity','s4b_theorem4'};
    case 'train', stages = {'s5_train'};
    case 'task',  stages = {'s6_retrieval'};
    case 'deploy',stages = {'s7_conv_fold','s8_cost'};
    otherwise, error('run_all: unknown mode %s', mode);
end

fprintf('ILSR simulation suite: %d stage(s), mode=%s\n', numel(stages), mode);
total = tic;
for i = 1:numel(stages)
    fprintf('\n===== [%d/%d] %s =====\n', i, numel(stages), stages{i});
    t0 = tic;
    run(fullfile('experiments', stages{i}));
    fprintf('----- %s finished in %.1f s -----\n', stages{i}, toc(t0));
end
fprintf('\nAll %d stage(s) finished in %.1f s.\n', numel(stages), toc(total));
fprintf('results: %s\n', fullfile(here, 'results'));
