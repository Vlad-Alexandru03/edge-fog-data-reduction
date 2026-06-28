clear; clc;
rng('default');

DATASET_PATH = fullfile('..', 'our_dataset.csv');
SENSOR_ID    = 1;
minpts       = 200;
epsilon      = 0.1;
OUTDIR_FIG   = fullfile('Outputs_OurDataset', 'figures');
if ~exist(OUTDIR_FIG, 'dir'); mkdir(OUTDIR_FIG); end

splitCfg = struct('size_training_set', 20*24*60, 'size_test_set', 60*24, ...
                  'number_of_test_sets', 10);

[Trainingset_orig, ~, Trainingset, ~] = prepare_our_dataset(DATASET_PATH, SENSOR_ID, splitCfg);

kD = pdist2(Trainingset, Trainingset, 'euclidean', 'Smallest', minpts);

figure('Visible', 'off');
plot(sort(kD(end, :)), 'LineWidth', 2);
title('DBSCAN k-distance graph');
xlabel(sprintf('Points sorted with %dth nearest distances', minpts));
ylabel(sprintf('%dth nearest distances', minpts));
set(gca, 'FontSize', 16); grid on;
yline(epsilon, '--r', sprintf('epsilon = %.2f', epsilon));
saveas(gcf, fullfile(OUTDIR_FIG, 'Fig3_DBSCAN_kdistance_OurDataset.png'));
close(gcf);

idx = dbscan(Trainingset, epsilon, minpts);
nC  = numel(unique(idx(idx > 0)));

figure('Visible', 'off');
gscatter(Trainingset_orig(:,1), Trainingset_orig(:,2), idx);
xlabel('Temperature (Centigrades)'); ylabel('Humidity (%)');
set(gca, 'FontSize', 16);
title(sprintf('DBSCAN (epsilon=%.2f, minpts=%d -> %d clusters + outliers)', epsilon, minpts, nC));
saveas(gcf, fullfile(OUTDIR_FIG, 'Fig3b_DBSCAN_clusters_OurDataset.png'));
close(gcf);

fprintf('DBSCAN k-distance + cluster figures saved under ./%s/\n', OUTDIR_FIG);
fprintf('DBSCAN found %d clusters (+ %d noise points) at epsilon=%.2f, minpts=%d.\n', ...
        nC, sum(idx == -1), epsilon, minpts);
