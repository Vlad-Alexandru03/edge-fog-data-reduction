clear; clc;
rng('default');

DATASET_PATH = fullfile('..', 'our_dataset.csv');
SENSOR_ID    = 1;
SENSOR_LIST  = 100:100:1000;
L            = 1440;
K_FIXED      = 5;
K_LIST_FIG16 = 1:15;
NOISE_VAR    = 0.1;
OUTDIR_FIG   = fullfile('Outputs_OurDataset', 'figures');
OUTDIR       = 'Outputs_OurDataset';
if ~exist(OUTDIR_FIG, 'dir'); mkdir(OUTDIR_FIG); end

splitCfg = struct('size_training_set', 20*24*60, 'size_test_set', 60*24, ...
                  'number_of_test_sets', 10);

[~, ~, Trainingset, ~] = prepare_our_dataset(DATASET_PATH, SENSOR_ID, splitCfg);
mu    = mean(Trainingset, 1);
Sigma = cov(Trainingset);

Nbig = SENSOR_LIST(end);
Aviz = mvnrnd(mu, Sigma, Nbig) + sqrt(NOISE_VAR) * randn(Nbig, 2);
figure('Visible', 'off');
scatter(Aviz(:,1), Aviz(:,2), 6, 'filled');
xlabel('Temperature (normalised)'); ylabel('Humidity (normalised)');
title(sprintf('Augmented dataset (%d sensors)', Nbig));
set(gca, 'FontSize', 14); grid on;
saveas(gcf, fullfile(OUTDIR_FIG, 'Fig12_AugmentedDataset_OurDataset.png'));
close(gcf);

nS          = numel(SENSOR_LIST);
learn_time  = zeros(nS, 1);
predict_time= zeros(nS, 1);
encode_time = zeros(nS, 1);

for s = 1:nS
    N = SENSOR_LIST(s);
    M = N * L;

    A = mvnrnd(mu, Sigma, M) + sqrt(NOISE_VAR) * randn(M, 2);

    t = tic;
    [~, C] = kmeans(A, K_FIXED, 'Distance', 'sqeuclidean', 'Display', 'off', 'Replicates', 1);
    learn_time(s) = toc(t);

    B = mvnrnd(mu, Sigma, M) + sqrt(NOISE_VAR) * randn(M, 2);
    t = tic;
    [~, lbl] = pdist2(C, B, 'euclidean', 'Smallest', 1);
    predict_time(s) = toc(t);

    t = tic;
    rle(lbl);
    encode_time(s) = toc(t);

    fprintf('N=%4d  learn=%.4fs  predict=%.4fs  encode=%.4fs\n', ...
            N, learn_time(s), predict_time(s), encode_time(s));
end

make_line_fig(SENSOR_LIST, learn_time,  'Number of sensors', 'Learning time (s)', ...
              'k-means learning time vs number of sensors', ...
              fullfile(OUTDIR_FIG, 'Fig13_LearningTime_OurDataset.png'));
make_line_fig(SENSOR_LIST, predict_time,'Number of sensors', 'Prediction time (s)', ...
              'Prediction time vs number of sensors', ...
              fullfile(OUTDIR_FIG, 'Fig14_PredictionTime_OurDataset.png'));
make_line_fig(SENSOR_LIST, encode_time, 'Number of sensors', 'RLE encoding time (s)', ...
              'RLE encoding time vs number of sensors', ...
              fullfile(OUTDIR_FIG, 'Fig15_EncodingTime_OurDataset.png'));

NK        = numel(K_LIST_FIG16);
learn_K   = zeros(NK, 1);
Mfixed    = SENSOR_LIST(end) * L;
Afixed    = mvnrnd(mu, Sigma, Mfixed) + sqrt(NOISE_VAR) * randn(Mfixed, 2);
for kk = 1:NK
    t = tic;
    kmeans(Afixed, K_LIST_FIG16(kk), 'Distance', 'sqeuclidean', 'Display', 'off', 'Replicates', 1);
    learn_K(kk) = toc(t);
    fprintf('K=%2d  learn=%.4fs\n', K_LIST_FIG16(kk), learn_K(kk));
end
make_line_fig(K_LIST_FIG16, learn_K, 'Number of Clusters K', 'Learning time (s)', ...
              sprintf('Learning time vs K (%d sensors)', SENSOR_LIST(end)), ...
              fullfile(OUTDIR_FIG, 'Fig16_LearningTime_vs_K_OurDataset.png'));

Stab = table(SENSOR_LIST(:), learn_time, predict_time, encode_time, ...
             'VariableNames', {'NumSensors','LearnTime_s','PredictTime_s','EncodeTime_s'});
writetable(Stab, fullfile(OUTDIR, 'Scalability_times_OurDataset.csv'));
fprintf('\nScalability figures + timings saved under ./%s/\n', OUTDIR);

function make_line_fig(x, y, xl, yl, ttl, outfile)
    figure('Visible', 'off');
    plot(x, y, '-o', 'LineWidth', 2);
    xlabel(xl); ylabel(yl); title(ttl);
    set(gca, 'FontSize', 14); grid on;
    saveas(gcf, outfile);
    close(gcf);
end

function data = rle(x)
    if iscell(x)
        i = cumsum([1 x{2}]);
        j = zeros(1, i(end)-1);
        j(i(1:end-1)) = 1;
        data = x{1}(cumsum(j));
    else
        if size(x,1) > size(x,2), x = x'; end
        i = [find(x(1:end-1) ~= x(2:end)) length(x)];
        data{2} = diff([0 i]);
        data{1} = x(i);
    end
end
