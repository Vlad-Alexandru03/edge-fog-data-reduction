clear; clc;
rng('default');

DATASET_PATH = fullfile('..', 'our_dataset.csv');
SENSOR_ID    = 1;
K_LIST       = [5 10 15];
n_replications = 50;
OUTDIR       = 'Outputs_OurDataset';

splitCfg = struct('size_training_set', 20*24*60, ...
                  'size_test_set',     60*24, ...
                  'number_of_test_sets', 10);
size_test_set       = splitCfg.size_test_set;
number_of_test_sets = splitCfg.number_of_test_sets;
size_training_set   = splitCfg.size_training_set;

if ~exist(OUTDIR, 'dir'); mkdir(OUTDIR); end

pipelineNames = {'K-means','GMM','Tree+KNN','Tree+Tree', ...
                 'Spectral+KNN','Spectral+Tree','DBSCAN+KNN','DBSCAN+Tree'};
nPipe = numel(pipelineNames);

mean_rle_all  = nan(nPipe, numel(K_LIST));
std_rle_all   = nan(nPipe, numel(K_LIST));
mean_huff_all = nan(nPipe, numel(K_LIST));
std_huff_all  = nan(nPipe, numel(K_LIST));
ttest_h_all   = nan(nPipe, numel(K_LIST));
ttest_p_all   = nan(nPipe, numel(K_LIST));
predtime_all  = nan(nPipe, numel(K_LIST));

for ki = 1:numel(K_LIST)
    n_classes = K_LIST(ki);
    fprintf('\n==================== k = %d classes ====================\n', n_classes);

    [Trainingset_orig, Testset_orig, Trainingset, Testset] = ...
        prepare_our_dataset(DATASET_PATH, SENSOR_ID, splitCfg);

    fileID      = fopen(fullfile(OUTDIR, sprintf('RESULTS-%d.txt', n_classes)), 'w');
    fileID_tex  = fopen(fullfile(OUTDIR, sprintf('RESULTS-rle-k-%d.tex.txt', n_classes)), 'w');
    fileID_tex_h= fopen(fullfile(OUTDIR, sprintf('RESULTS-huff-k-%d.tex.txt', n_classes)), 'w');

    prediction_time = zeros(nPipe, 1);

    symbols = 1:n_classes;
    p = (1/n_classes) * ones(n_classes, 1);
    dict = huffmandict(symbols, p);

    [idx, C, ~] = kmeans(Trainingset, n_classes, 'Distance', 'sqeuclidean', ...
                         'Display', 'final', 'Replicates', n_replications);
    tStart = tic;
    [~, idx_test] = pdist2(C, Testset, 'euclidean', 'Smallest', 1);
    prediction_time(1) = toc(tStart);
    writematrix([Trainingset_orig, idx],  fullfile(OUTDIR, sprintf('Output-train-kmeans-%d.csv', n_classes)));
    writematrix([Testset_orig, idx_test'],fullfile(OUTDIR, sprintf('Output-kmeans-%d.csv',       n_classes)));
    p = hist(idx, symbols) / size_training_set;
    dict = huffmandict(symbols, p);
    [mean_rle_all(1,ki), std_rle_all(1,ki), mean_huff_all(1,ki), std_huff_all(1,ki), ttest_h_all(1,ki), ttest_p_all(1,ki)] = ...
        make_statistics('K-means', idx_test, fileID, fileID_tex, fileID_tex_h, size_test_set, number_of_test_sets, n_classes, dict);

    gmmoptions = statset('MaxIter', 1000);
    GMModel = fitgmdist(Trainingset, n_classes, 'Replicates', n_replications, ...
                        'RegularizationValue', 1e-5, 'Options', gmmoptions);
    idx = cluster(GMModel, Trainingset);
    tStart = tic;
    idx_test = cluster(GMModel, Testset);
    prediction_time(2) = toc(tStart);
    writematrix([Trainingset_orig, idx],     fullfile(OUTDIR, sprintf('Output-train-GMM-%d.csv', n_classes)));
    writematrix([Testset_orig, idx_test],    fullfile(OUTDIR, sprintf('Output-GMM-%d.csv',       n_classes)));
    p = hist(idx, symbols) / size_training_set;
    dict = huffmandict(symbols, p);
    [mean_rle_all(2,ki), std_rle_all(2,ki), mean_huff_all(2,ki), std_huff_all(2,ki), ttest_h_all(2,ki), ttest_p_all(2,ki)] = ...
        make_statistics('GMM', idx_test, fileID, fileID_tex, fileID_tex_h, size_test_set, number_of_test_sets, n_classes, dict);

    idx = clusterdata(Trainingset, 'Linkage', 'ward', 'SaveMemory', 'on', 'Maxclust', n_classes);
    writematrix([Trainingset_orig, idx], fullfile(OUTDIR, sprintf('Output-train-Hierarch-%d.csv', n_classes)));

    Mdl = fitcknn(Trainingset, idx, 'NumNeighbors', 1, 'Distance', 'seuclidean', 'Standardize', 1);
    tStart = tic; idx_test = predict(Mdl, Testset); prediction_time(3) = toc(tStart);
    writematrix([Testset_orig, idx_test], fullfile(OUTDIR, sprintf('Output-Hierarc_Knn-%d.csv', n_classes)));
    p = hist(idx, symbols) / size_training_set; dict = huffmandict(symbols, p);
    [mean_rle_all(3,ki), std_rle_all(3,ki), mean_huff_all(3,ki), std_huff_all(3,ki), ttest_h_all(3,ki), ttest_p_all(3,ki)] = ...
        make_statistics('Tree+KNN', idx_test, fileID, fileID_tex, fileID_tex_h, size_test_set, number_of_test_sets, n_classes, dict);

    Mdl = fitctree(Trainingset, idx);
    tStart = tic; idx_test = predict(Mdl, Testset); prediction_time(4) = toc(tStart);
    writematrix([Testset_orig, idx_test], fullfile(OUTDIR, sprintf('Output-Hierarc_Tree-%d.csv', n_classes)));
    p = hist(idx, symbols) / size_training_set; dict = huffmandict(symbols, p);
    [mean_rle_all(4,ki), std_rle_all(4,ki), mean_huff_all(4,ki), std_huff_all(4,ki), ttest_h_all(4,ki), ttest_p_all(4,ki)] = ...
        make_statistics('Tree+Tree', idx_test, fileID, fileID_tex, fileID_tex_h, size_test_set, number_of_test_sets, n_classes, dict);

    [idx, ~, ~] = spectralcluster(Trainingset, n_classes);
    writematrix([Trainingset_orig, idx], fullfile(OUTDIR, sprintf('Output-train-Spectral-%d.csv', n_classes)));

    Mdl = fitcknn(Trainingset, idx, 'NumNeighbors', 1, 'Distance', 'seuclidean', 'Standardize', 1);
    tStart = tic; idx_test = predict(Mdl, Testset); prediction_time(5) = toc(tStart);
    writematrix([Testset_orig, idx_test], fullfile(OUTDIR, sprintf('Output-Spectral_Knn-%d.csv', n_classes)));
    p = hist(idx, symbols) / size_training_set; dict = huffmandict(symbols, p);
    [mean_rle_all(5,ki), std_rle_all(5,ki), mean_huff_all(5,ki), std_huff_all(5,ki), ttest_h_all(5,ki), ttest_p_all(5,ki)] = ...
        make_statistics('Spectral+KNN', idx_test, fileID, fileID_tex, fileID_tex_h, size_test_set, number_of_test_sets, n_classes, dict);

    Mdl = fitctree(Trainingset, idx);
    tStart = tic; idx_test = predict(Mdl, Testset); prediction_time(6) = toc(tStart);
    writematrix([Testset_orig, idx_test], fullfile(OUTDIR, sprintf('Output-Spectral_Tree-%d.csv', n_classes)));
    p = hist(idx, symbols) / size_training_set; dict = huffmandict(symbols, p);
    [mean_rle_all(6,ki), std_rle_all(6,ki), mean_huff_all(6,ki), std_huff_all(6,ki), ttest_h_all(6,ki), ttest_p_all(6,ki)] = ...
        make_statistics('Spectral+Tree', idx_test, fileID, fileID_tex, fileID_tex_h, size_test_set, number_of_test_sets, n_classes, dict);

    minpts  = 200;
    epsilon = 0.1;
    idx = dbscan(Trainingset, epsilon, minpts);
    writematrix([Trainingset_orig, idx], fullfile(OUTDIR, sprintf('Output-train-DBSCAN-%d.csv', n_classes)));

    Mdl = fitcknn(Trainingset, idx, 'NumNeighbors', 2, 'Distance', 'seuclidean', 'Standardize', 1);
    tStart = tic; idx_test = predict(Mdl, Testset); prediction_time(7) = toc(tStart);
    writematrix([Testset_orig, idx_test], fullfile(OUTDIR, sprintf('Output-DBSCAN_Knn-%d.csv', n_classes)));
    symbols_db = 0:max(idx+1);
    p = hist(idx+1, symbols_db) / size_training_set;
    dict = huffmandict(symbols_db, p);
    [mean_rle_all(7,ki), std_rle_all(7,ki), mean_huff_all(7,ki), std_huff_all(7,ki), ttest_h_all(7,ki), ttest_p_all(7,ki)] = ...
        make_statistics('DBSCAN+KNN', idx_test+1, fileID, fileID_tex, fileID_tex_h, size_test_set, number_of_test_sets, n_classes, dict);

    Mdl = fitctree(Trainingset, idx);
    tStart = tic; idx_test = predict(Mdl, Testset); prediction_time(8) = toc(tStart);
    writematrix([Testset_orig, idx_test], fullfile(OUTDIR, sprintf('Output-DBSCAN_Tree-%d.csv', n_classes)));
    symbols_db = 0:max(idx+2);
    p = hist(idx+1, symbols_db) / size_training_set;
    dict = huffmandict(symbols_db, p);
    [mean_rle_all(8,ki), std_rle_all(8,ki), mean_huff_all(8,ki), std_huff_all(8,ki), ttest_h_all(8,ki), ttest_p_all(8,ki)] = ...
        make_statistics('DBSCAN+Tree', idx_test+1, fileID, fileID_tex, fileID_tex_h, size_test_set, number_of_test_sets, n_classes, dict);

    predtime_all(:, ki) = prediction_time;
    fprintf('Prediction times (s) for k=%d:\n', n_classes); disp(prediction_time');

    fclose(fileID); fclose(fileID_tex); fclose(fileID_tex_h);
end

summaryRows = {};
for ki = 1:numel(K_LIST)
    for pi = 1:nPipe
        summaryRows(end+1, :) = { pipelineNames{pi}, K_LIST(ki), ...
            mean_rle_all(pi,ki),  std_rle_all(pi,ki), ...
            mean_huff_all(pi,ki), std_huff_all(pi,ki), ...
            ttest_h_all(pi,ki),   ttest_p_all(pi,ki) };
    end
end
Summary = cell2table(summaryRows, 'VariableNames', ...
    {'Pipeline','k','RLE_mean_pct','RLE_std','Huffman_mean_pct','Huffman_std','tTest_h','tTest_p'});
writetable(Summary, fullfile(OUTDIR, 'Compression_summary_OurDataset.csv'));

PredT = array2table(predtime_all, 'VariableNames', ...
    arrayfun(@(k) sprintf('k_%d', k), K_LIST, 'UniformOutput', false));
PredT.Pipeline = pipelineNames(:);
PredT = movevars(PredT, 'Pipeline', 'Before', 1);
writetable(PredT, fullfile(OUTDIR, 'PredictionTime_Table5_OurDataset.csv'));

fprintf('\nDONE. Compression (Tables 2&3), t-tests, and prediction times (Table 5)\n');
fprintf('written to ./%s/\n', OUTDIR);
disp(Summary);

function [mean_rle, std_rle, mean_huff, std_huff, h, pval] = ...
         make_statistics(classifier, idx_2, fileID, fileID_tex, fileID_tex_huff, ...
                         size_test_set, number_of_test_sets, n_classes, dict)

    size_vector      = zeros(number_of_test_sets, 1);
    size_vector_huff = zeros(number_of_test_sets, 1);

    Z = reshape(idx_2, size_test_set, number_of_test_sets);

    for i = 1:number_of_test_sets
        rle_data       = rle(Z(:, i));
        size_cells     = size(rle_data{1});
        size_vector(i) = size_cells(2);

        huff_data           = huffmanenco(Z(:, i), dict);
        size_cells          = size(huff_data);
        size_vector_huff(i) = size_cells(1);
    end

    mean_rle  = 100 * (16 * 2 * mean(size_vector)) / (size_test_set * 2 * 32);
    std_rle   = 100 * (16 * 2 * std(size_vector))  / (size_test_set * 2 * 32);
    mean_huff = 100 * mean(size_vector_huff)        / (size_test_set * 2 * 32);
    std_huff  = 100 * std(size_vector_huff)         / (size_test_set * 2 * 32);

    [h, pval] = ttest2(size_vector, size_vector_huff);

    fprintf('%s: %d classes:\tRLE mean %.1f std %.2f HUFFMAN mean %.1f std %.2f Student T Test %d p-value %f.\n', ...
            classifier, n_classes, mean_rle, std_rle, mean_huff, std_huff, h, pval);
    fprintf(fileID, '%s: %d classes:\tRLE mean %.1f std %.2f HUFFMAN mean %.1f std %.2f Student T Test %d p-value %f.\n', ...
            classifier, n_classes, mean_rle, std_rle, mean_huff, std_huff, h, pval);
    fprintf(fileID_tex,      '& $(%.1f \\pm %.2f)$\\\\\n', mean_rle,  std_rle);
    fprintf(fileID_tex_huff, '$(%.1f \\pm %.2f)$\\\\\n',   mean_huff, std_huff);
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
