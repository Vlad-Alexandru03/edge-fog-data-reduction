clear; clc;
rng('default');

DATASET_PATH = fullfile('..', 'our_dataset.csv');
SENSOR_ID    = 1;
K_LIST       = [5 10 15];
n_replications = 50;
OUTDIR       = fullfile('Outputs_OurDataset', 'figures');
if ~exist(OUTDIR, 'dir'); mkdir(OUTDIR); end

splitCfg = struct('size_training_set', 20*24*60, 'size_test_set', 60*24, ...
                  'number_of_test_sets', 10);

colors = [1,0,0; 0,0.9,0; 0,0,1; 1,0.8,0; 1,0,1; 0,0.9,0.9; 1,0.5,0; ...
          0,0.5,1; 1,0,0.5; 0.5,0.5,0; 1,0,1; 0.2,0,1; 1,0.5,0; 0.5,0,1; ...
          1,0,1; 0.5,0,0.5; 1,0,0; 0.7,0.7,0; 0,1,0; 1,0,1];

[Trainingset_orig, Testset_orig, Trainingset, Testset] = ...
    prepare_our_dataset(DATASET_PATH, SENSOR_ID, splitCfg);

for k = K_LIST
    [~, C] = kmeans(Trainingset, k, 'Distance', 'sqeuclidean', ...
                    'Display', 'off', 'Replicates', n_replications);
    [~, idx_test] = pdist2(C, Testset, 'euclidean', 'Smallest', 1);
    plot_scatter(Testset_orig, idx_test', colors, sprintf('K-means (%d classes)', k), ...
                 fullfile(OUTDIR, sprintf('Fig_Kmeans_k%d_OurDataset.png', k)));

    gmmoptions = statset('MaxIter', 1000);
    GMModel = fitgmdist(Trainingset, k, 'Replicates', n_replications, ...
                        'RegularizationValue', 1e-5, 'Options', gmmoptions);
    idx_test = cluster(GMModel, Testset);
    plot_scatter(Testset_orig, idx_test, colors, sprintf('Gaussian Mixture (%d classes)', k), ...
                 fullfile(OUTDIR, sprintf('Fig_GMM_k%d_OurDataset.png', k)));

    idx = clusterdata(Trainingset, 'Linkage', 'ward', 'SaveMemory', 'on', 'Maxclust', k);
    Mdl = fitctree(Trainingset, idx);
    idx_test = predict(Mdl, Testset);
    plot_scatter(Testset_orig, idx_test, colors, sprintf('Hierarchical Tree (%d classes)', k), ...
                 fullfile(OUTDIR, sprintf('Fig_Hierarchical_k%d_OurDataset.png', k)));

    idx = spectralcluster(Trainingset, k);
    Mdl = fitcknn(Trainingset, idx, 'NumNeighbors', 1, 'Distance', 'seuclidean', 'Standardize', 1);
    idx_test = predict(Mdl, Testset);
    plot_scatter(Testset_orig, idx_test, colors, sprintf('Spectral (%d classes)', k), ...
                 fullfile(OUTDIR, sprintf('Fig_Spectral_k%d_OurDataset.png', k)));
end

minpts = 200; epsilon = 0.1;
idx = dbscan(Trainingset, epsilon, minpts);
nC = numel(unique(idx(idx > 0)));
figure('Visible', 'off');
gscatter(Trainingset_orig(:,1), Trainingset_orig(:,2), idx);
xlabel('Temperature (Centigrades)'); ylabel('Humidity (%)');
set(gca, 'FontSize', 16);
title(sprintf('DBSCAN (%d classes + outliers)', nC));
saveas(gcf, fullfile(OUTDIR, 'Fig_DBSCAN_OurDataset.png'));
close(gcf);

fprintf('Clustering scatter figures saved to ./%s/\n', OUTDIR);

function plot_scatter(XYorig, labels, colors, ttl, outfile)
    g = unique(labels);
    nG = numel(g);
    figure('Visible', 'off');
    gscatter(XYorig(:,1), XYorig(:,2), labels, colors(1:min(nG, size(colors,1)), :));
    xlabel('Temperature (Centigrades)');
    ylabel('Humidity (%)');
    set(gca, 'FontSize', 16);
    title(ttl);
    legend(gca, 'off');
    saveas(gcf, outfile);
    close(gcf);
end
