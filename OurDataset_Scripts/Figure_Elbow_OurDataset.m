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

[~, ~, Trainingset, ~] = prepare_our_dataset(DATASET_PATH, SENSOR_ID, splitCfg);

Result_City     = zeros(K_MAX, 2);
Result_Euclides = zeros(K_MAX, 2);

for i = 1:K_MAX
    [~, ~, sumdist_cb] = kmeans(Trainingset, i, 'Distance', 'cityblock', ...
                                'Display', 'off', 'Replicates', n_replications);
    Result_City(i, :) = [i, sum(sumdist_cb)];

    [~, ~, sumdist_eu] = kmeans(Trainingset, i, 'Distance', 'sqeuclidean', ...
                                'Display', 'off', 'Replicates', n_replications);
    Result_Euclides(i, :) = [i, sum(sumdist_eu)];

    fprintf('K=%2d  cityblock=%.3f  sqeuclidean=%.3f\n', i, ...
            Result_City(i,2), Result_Euclides(i,2));
end

figure('Visible', 'off');
plot(Result_City(:,1), Result_City(:,2), '-.o', ...
     Result_Euclides(:,1), Result_Euclides(:,2), '-x', 'LineWidth', 2);
legend('City Block Distance', 'Euclidean Distance');
xlabel('Number of Clusters K');
ylabel('Sum of Within-Cluster Distances');
set(gca, 'FontSize', 14);
saveas(gcf, fullfile(OUTDIR_FIG, 'Fig9_Elbow_OurDataset.png'));
close(gcf);

Elbow = table((1:K_MAX)', Result_City(:,2), Result_Euclides(:,2), ...
              'VariableNames', {'K', 'CityBlock_WCSS', 'Euclidean_WCSS'});
writetable(Elbow, fullfile(OUTDIR, 'Elbow_values_OurDataset.csv'));

fprintf('Elbow figure + values saved under ./%s/\n', OUTDIR);
