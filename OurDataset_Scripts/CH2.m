clear; clc;
rng('default');

DATASET_PATH = fullfile('..', 'our_dataset.csv');
SENSOR_ID    = 1;
K_MAX        = 20;
OUTDIR_FIG   = fullfile('Outputs_OurDataset', 'figures');
OUTDIR       = 'Outputs_OurDataset';
if ~exist(OUTDIR_FIG, 'dir'); mkdir(OUTDIR_FIG); end

splitCfg = struct('size_training_set', 7*24*60, ...
                  'size_test_set', 1*24*60, ...
                  'number_of_test_sets', 3);

[~, ~, Trainingset, Testset] = prepare_our_dataset(DATASET_PATH, SENSOR_ID, splitCfg);

gmmoptions = statset('MaxIter', 1000);

nTest   = size(Testset, 1);
clust_K = zeros(nTest, K_MAX);
clust_T = zeros(nTest, K_MAX);
clust_G = zeros(nTest, K_MAX);
clust_S = zeros(nTest, K_MAX);
clust_Kcb = zeros(nTest, K_MAX);

gmm_ok = true(1, K_MAX);
for i = 1:K_MAX
    fprintf('Calinski-Harabasz sweep: K = %d / %d\n', i, K_MAX);

    clust_S(:, i) = spectralcluster(Testset, i);

    idx = clusterdata(Trainingset, 'Linkage', 'ward', 'SaveMemory', 'on', 'Maxclust', i);
    Mdl = fitctree(Trainingset, idx);
    clust_T(:, i) = predict(Mdl, Testset);

    try
        GMModel = fitgmdist(Trainingset, i, 'Replicates', 5, ...
                            'RegularizationValue', 1e-5, 'Options', gmmoptions);
        clust_G(:, i) = cluster(GMModel, Testset);
    catch ME
        warning('GMM failed at K=%d (%s); excluded from GMM CH curve.', i, ME.message);
        clust_G(:, i) = 1; gmm_ok(i) = false;
    end

    clust_K(:, i)   = kmeans(Testset, i, 'Distance', 'sqeuclidean', 'Display', 'off', 'Replicates', 5);
    clust_Kcb(:, i) = kmeans(Testset, i, 'Distance', 'cityblock',   'Display', 'off', 'Replicates', 5);
end

CH_K = nan(1, K_MAX); CH_T = CH_K; CH_G = CH_K; CH_S = CH_K; CH_Kcb = CH_K;
for i = 1:K_MAX
    CH_K(i)   = chval(Testset, clust_K(:, i));
    CH_T(i)   = chval(Testset, clust_T(:, i));
    if gmm_ok(i), CH_G(i) = chval(Testset, clust_G(:, i)); end
    CH_S(i)   = chval(Testset, clust_S(:, i));
    CH_Kcb(i) = chval(Testset, clust_Kcb(:, i));
end

K = 1:K_MAX;

figure('Visible', 'off');
plot(K, CH_G/1e4, ':o', K, CH_T/1e4, '-x', K, CH_K/1e4, '--+', K, CH_S/1e4, '-.d', 'LineWidth', 2);
set(gca, 'FontSize', 14);
title('Calinski-Harabasz Criterion');
ylabel('Calinski Harabasz Distances (x 10^4)');
xlabel('Number of Clusters K');
legend('Gaussian Mixture', 'Hierarchical', 'K-means', 'Spectral');
saveas(gcf, fullfile(OUTDIR_FIG, 'Fig10_CalinskiHarabasz_OurDataset.png'));
close(gcf);

figure('Visible', 'off');
plot(K, CH_Kcb/1e4, ':o', K, CH_K/1e4, '-x', 'LineWidth', 2);
xlabel('Number of Clusters K');
ylabel('Calinski Harabasz Distances (x 10^4)');
legend('City Block Distance', 'Euclidean Distance');
set(gca, 'FontSize', 14);
saveas(gcf, fullfile(OUTDIR_FIG, 'Fig10b_Kmeans_CB_vs_Euclid_CH.png'));
close(gcf);

CHtab = table(K', CH_G', CH_T', CH_K', CH_S', CH_Kcb', 'VariableNames', ...
    {'K', 'GMM_CH', 'Hierarchical_CH', 'Kmeans_CH', 'Spectral_CH', 'Kmeans_CityBlock_CH'});
writetable(CHtab, fullfile(OUTDIR, 'CalinskiHarabasz_values_OurDataset.csv'));

fprintf('Calinski-Harabasz figures + values saved under ./%s/\n', OUTDIR);

function v = chval(X, y)
    v = NaN;
    try
        if numel(unique(y)) >= 2
            e = evalclusters(X, y, 'CalinskiHarabasz');
            v = e.CriterionValues;
        end
    catch
        v = NaN;
    end
end
