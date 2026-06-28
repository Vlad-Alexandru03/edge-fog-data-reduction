clear; clc;
rng('default');

DATASET_PATH = fullfile('..', 'our_dataset.csv');
SENSOR_ID    = 1;
K_MAX        = 30;
n_replications = 50;
OUTDIR_FIG   = fullfile('Outputs_OurDataset', 'figures');
OUTDIR       = 'Outputs_OurDataset';
if ~exist(OUTDIR_FIG, 'dir'); mkdir(OUTDIR_FIG); end

splitCfg = struct('size_training_set', 20*24*60, 'size_test_set', 60*24, ...
                  'number_of_test_sets', 10);

[Trainingset_orig, Testset_orig, Trainingset, Testset] = ...
    prepare_our_dataset(DATASET_PATH, SENSOR_ID, splitCfg);

err_T = zeros(K_MAX, 1);
err_H = zeros(K_MAX, 1);

for K = 1:K_MAX
    [idx_train, C] = kmeans(Trainingset, K, 'Distance', 'sqeuclidean', ...
                            'Display', 'off', 'Replicates', n_replications);

    centers_orig = zeros(K, 2);
    for c = 1:K
        m = (idx_train == c);
        if any(m)
            centers_orig(c, :) = mean(Trainingset_orig(m, :), 1);
        else
            centers_orig(c, :) = NaN;
        end
    end

    [~, idx_test] = pdist2(C, Testset, 'euclidean', 'Smallest', 1);
    idx_test = idx_test(:);

    recon = centers_orig(idx_test, :);
    pe    = abs(Testset_orig - recon) ./ Testset_orig;
    err_T(K) = 100 * mean(pe(:, 1), 'omitnan');
    err_H(K) = 100 * mean(pe(:, 2), 'omitnan');

    fprintf('K=%2d  mean%%err  T=%.3f%%  H=%.3f%%\n', K, err_T(K), err_H(K));
end

K = (1:K_MAX)';
figure('Visible', 'off');
plot(K, err_T, '-o', K, err_H, '-x', 'LineWidth', 2);
xlabel('Number of Clusters K');
ylabel('Percentage Error (%)');
title('Percentage Error for the K-means algorithm');
legend('Temperature', 'Humidity');
set(gca, 'FontSize', 14); grid on;
saveas(gcf, fullfile(OUTDIR_FIG, 'Fig11_PercentageError_OurDataset.png'));
close(gcf);

ErrTab = table(K, err_T, err_H, 'VariableNames', {'K', 'Error_Temperature_pct', 'Error_Humidity_pct'});
writetable(ErrTab, fullfile(OUTDIR, 'PercentageError_values_OurDataset.csv'));

fprintf('Percentage-error figure + values saved under ./%s/\n', OUTDIR);
