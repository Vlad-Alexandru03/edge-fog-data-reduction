clear; clc;
rng('default');

DATASET_PATH = fullfile('..', 'our_dataset.csv');
SENSOR_ID    = 1;
K_LIST       = [5 10 15];
n_replications = 50;
OUTDIR       = 'Outputs_OurDataset';
if ~exist(OUTDIR, 'dir'); mkdir(OUTDIR); end

splitCfg = struct('size_training_set', 20*24*60, 'size_test_set', 60*24, ...
                  'number_of_test_sets', 10);
size_test_set       = splitCfg.size_test_set;
number_of_test_sets = splitCfg.number_of_test_sets;

[~, ~, Trainingset, Testset] = prepare_our_dataset(DATASET_PATH, SENSOR_ID, splitCfg);

algoNames = {'K-means','GMM','Hierarchical','Spectral','DBSCAN'};
nAlgo = numel(algoNames);

db_idx_test = get_test_labels('DBSCAN', Trainingset, Testset, NaN, n_replications);

anovaP = nan(numel(K_LIST), 1);

for ki = 1:numel(K_LIST)
    k = K_LIST(ki);
    fprintf('\n==================== k = %d ====================\n', k);

    M = zeros(number_of_test_sets, nAlgo);
    for a = 1:nAlgo
        if strcmp(algoNames{a}, 'DBSCAN')
            idx_test = db_idx_test;
        else
            idx_test = get_test_labels(algoNames{a}, Trainingset, Testset, k, n_replications);
        end
        M(:, a) = daily_rle_pct(idx_test, size_test_set, number_of_test_sets);
    end

    anovaP(ki) = anova1(M, algoNames, 'off');
    fprintf('ANOVA across algorithms: p = %.4f\n', anovaP(ki));

    P = nan(nAlgo);
    for i = 1:nAlgo
        for j = 1:nAlgo
            if i ~= j
                [~, P(i, j)] = ttest2(M(:, i), M(:, j));
            end
        end
    end
    Ptab = array2table(P, 'VariableNames', algoNames, 'RowNames', algoNames);
    writetable(Ptab, fullfile(OUTDIR, sprintf('StatTest_Pairwise_k%d_OurDataset.csv', k)), ...
               'WriteRowNames', true);
    fprintf('Pairwise t-test p-values (k=%d):\n', k); disp(Ptab);
end

Atab = table(K_LIST(:), anovaP, 'VariableNames', {'k', 'ANOVA_pValue'});
writetable(Atab, fullfile(OUTDIR, 'StatTest_ANOVA_OurDataset.csv'));
fprintf('\nStatistical-analysis tables saved under ./%s/\n', OUTDIR);

function idx_test = get_test_labels(algo, Trainingset, Testset, k, n_replications)
    switch algo
        case 'K-means'
            [~, C] = kmeans(Trainingset, k, 'Distance', 'sqeuclidean', ...
                            'Display', 'off', 'Replicates', n_replications);
            [~, idx_test] = pdist2(C, Testset, 'euclidean', 'Smallest', 1);
            idx_test = idx_test(:);
        case 'GMM'
            gmmoptions = statset('MaxIter', 1000);
            GMModel  = fitgmdist(Trainingset, k, 'Replicates', n_replications, ...
                                 'RegularizationValue', 1e-5, 'Options', gmmoptions);
            idx_test = cluster(GMModel, Testset);
        case 'Hierarchical'
            idx = clusterdata(Trainingset, 'Linkage', 'ward', 'SaveMemory', 'on', 'Maxclust', k);
            Mdl = fitctree(Trainingset, idx);
            idx_test = predict(Mdl, Testset);
        case 'Spectral'
            idx = spectralcluster(Trainingset, k);
            Mdl = fitctree(Trainingset, idx);
            idx_test = predict(Mdl, Testset);
        case 'DBSCAN'
            idx = dbscan(Trainingset, 0.1, 200);
            Mdl = fitctree(Trainingset, idx);
            idx_test = predict(Mdl, Testset);
        otherwise
            error('Unknown algorithm "%s".', algo);
    end
    idx_test = idx_test(:);
end

function pct = daily_rle_pct(idx_test, size_test_set, number_of_test_sets)
    Z   = reshape(idx_test, size_test_set, number_of_test_sets);
    pct = zeros(number_of_test_sets, 1);
    for i = 1:number_of_test_sets
        r = rle(Z(:, i));
        runs = size(r{1}, 2);
        pct(i) = 100 * (16 * 2 * runs) / (size_test_set * 2 * 32);
    end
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
