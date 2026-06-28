clear; clc;
rng('default');

DATASET_PATH = fullfile('..', 'our_dataset.csv');
SENSOR_ID    = 1;
N_CLASSES    = 10;
KFOLD        = 5;
OUTDIR       = 'Outputs_OurDataset';
if ~exist(OUTDIR, 'dir'); mkdir(OUTDIR); end

splitCfg = struct('size_training_set', 20*24*60, 'size_test_set', 60*24, ...
                  'number_of_test_sets', 10);

[~, ~, Trainingset, ~] = prepare_our_dataset(DATASET_PATH, SENSOR_ID, splitCfg);

labels.Hierarchical = clusterdata(Trainingset, 'Linkage', 'ward', ...
                                  'SaveMemory', 'on', 'Maxclust', N_CLASSES);
labels.Spectral     = spectralcluster(Trainingset, N_CLASSES);

db = dbscan(Trainingset, 0.1, 200);
[~, ~, db] = unique(db);
labels.DBSCAN = db;

clusterings = fieldnames(labels);

clf_names = {'Decision Tree','k-Nearest Neighbour','Linear Discriminant', ...
             'Quadratic Discriminant','Naive Bayes','Support Vector Machine', ...
             'Ensemble','Artificial Neural Network'};

clf_fcns = { ...
    @(X,y) fitctree(X, y), ...
    @(X,y) fitcknn(X, y, 'NumNeighbors', 1), ...
    @(X,y) fitcdiscr(X, y, 'DiscrimType', 'linear'), ...
    @(X,y) fitcdiscr(X, y, 'DiscrimType', 'pseudoQuadratic'), ...
    @(X,y) fitcnb(X, y), ...
    @(X,y) fitcecoc(X, y, 'Learners', templateSVM('KernelFunction','linear')), ...
    @(X,y) fitcensemble(X, y, 'Method', 'AdaBoostM2'), ...
    @(X,y) fitcnet(X, y, 'LayerSizes', 10, 'Activations', 'relu') };

nClf = numel(clf_names);
nClu = numel(clusterings);
acc  = nan(nClf, nClu);

for cc = 1:nClu
    y = labels.(clusterings{cc});
    fprintf('\n=== Clustering: %s (%d classes) ===\n', clusterings{cc}, numel(unique(y)));
    for ii = 1:nClf
        acc(ii, cc) = cv_accuracy(clf_fcns{ii}, Trainingset, y, KFOLD);
        fprintf('  %-26s %6.2f %%\n', clf_names{ii}, acc(ii, cc));
    end
end

T1 = array2table(acc, 'VariableNames', clusterings, 'RowNames', clf_names);
writetable(T1, fullfile(OUTDIR, 'ClassificationAccuracy_Table1_OurDataset.csv'), ...
           'WriteRowNames', true);
disp(T1);
fprintf('\nTable 1 (classification accuracy) saved to ./%s/\n', OUTDIR);

function a = cv_accuracy(trainFcn, X, y, kfold)
    try
        Mdl = trainFcn(X, y);
        cv  = crossval(Mdl, 'KFold', kfold);
        a   = 100 * (1 - kfoldLoss(cv));
    catch ME
        warning('Classifier failed (%s); reporting NaN.', ME.message);
        a = NaN;
    end
end
