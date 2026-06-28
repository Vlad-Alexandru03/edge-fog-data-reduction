clear; clc;
rng('default');

DATASET_PATH   = fullfile('..', 'our_dataset.csv');
SENSOR_ID      = 2;
K_LIST         = [5 10 15];
n_replications = 50;
OUTDIR         = 'Outputs_OurDataset';
OUTFIG         = fullfile(OUTDIR, 'figures');

RUN.compression_predtime_stats = true;
RUN.accuracy                   = true;
RUN.elbow                      = true;
RUN.calinski                   = true;
RUN.dbscan_kdist               = true;
RUN.percentage_error           = true;
RUN.scalability                = true;

ACC_CLASSES   = 10;
KFOLD         = 5;
ELBOW_KMAX    = 30;
CH_KMAX       = 20;
PE_KMAX       = 30;
SCAL_SENSORS  = 100:100:1000;
SCAL_L        = 1440;
SCAL_NOISEVAR = 0.1;

GMM_REG       = 1e-5;

splitCfg = struct('size_training_set', 20*24*60, ...
                  'size_test_set',     60*24, ...
                  'number_of_test_sets', 10);
size_test_set       = splitCfg.size_test_set;
number_of_test_sets = splitCfg.number_of_test_sets;
size_training_set   = splitCfg.size_training_set;

if ~exist(OUTDIR, 'dir'); mkdir(OUTDIR); end
if ~exist(OUTFIG, 'dir'); mkdir(OUTFIG); end

colors = [1,0,0; 0,0.9,0; 0,0,1; 1,0.8,0; 1,0,1; 0,0.9,0.9; 1,0.5,0; ...
          0,0.5,1; 1,0,0.5; 0.5,0.5,0; 1,0,1; 0.2,0,1; 1,0.5,0; 0.5,0,1; ...
          1,0,1; 0.5,0,0.5; 1,0,0; 0.7,0.7,0; 0,1,0; 1,0,1];

diary(fullfile(OUTDIR, 'RunAll_log.txt')); diary on;
fprintf('================ RunAll_OurDataset : %s ================\n', datestr(now));

[Trainingset_orig, Testset_orig, Trainingset, Testset, info] = ...
    prepare_our_dataset(DATASET_PATH, SENSOR_ID, splitCfg);
disp(info);

pipelineNames = {'K-means','GMM','Tree+KNN','Tree+Tree', ...
                 'Spectral+KNN','Spectral+Tree','DBSCAN+KNN','DBSCAN+Tree'};
nPipe = numel(pipelineNames);
summary_rle  = nan(nPipe, numel(K_LIST));
summary_huff = nan(nPipe, numel(K_LIST));
summary_pt   = nan(nPipe, numel(K_LIST));

if RUN.compression_predtime_stats
for ki = 1:numel(K_LIST)
    k = K_LIST(ki);
    fprintf('\n############################ k = %d ############################\n', k);

    symbols = 1:k;
    prediction_time = zeros(nPipe, 1);
    rle_pct  = zeros(nPipe, 1);  rle_sd  = zeros(nPipe, 1);
    huf_pct  = zeros(nPipe, 1);  huf_sd  = zeros(nPipe, 1);
    tt_h     = zeros(nPipe, 1);  tt_p    = zeros(nPipe, 1);

    statRuns = struct();

    [idxKM, C] = kmeans(Trainingset, k, 'Distance','sqeuclidean','Display','off','Replicates',n_replications);
    t=tic; [~, it] = pdist2(C, Testset, 'euclidean','Smallest',1); prediction_time(1)=toc(t); it=it(:);
    dict = huffmandict(symbols, hist(idxKM, symbols)/size_training_set);
    [rr, hb] = daily_raw(it, dict, size_test_set, number_of_test_sets);
    [rle_pct(1),rle_sd(1),huf_pct(1),huf_sd(1),tt_h(1),tt_p(1)] = pcts(rr,hb,size_test_set);
    statRuns.Kmeans = rr;
    save_scatter(Testset_orig, it, colors, sprintf('K-means (%d classes)',k), fullfile(OUTFIG,sprintf('Fig_Kmeans_k%d.png',k)));

    try
        GMM = fitgmdist(Trainingset, k, 'Replicates', n_replications, ...
                        'RegularizationValue', GMM_REG, 'Options', statset('MaxIter',1000));
        idxG = cluster(GMM, Trainingset);
        t=tic; it = cluster(GMM, Testset); prediction_time(2)=toc(t);
        dict = huffmandict(symbols, hist(idxG, symbols)/size_training_set);
        [rr, hb] = daily_raw(it, dict, size_test_set, number_of_test_sets);
        [rle_pct(2),rle_sd(2),huf_pct(2),huf_sd(2),tt_h(2),tt_p(2)] = pcts(rr,hb,size_test_set);
        statRuns.GMM = rr;
        save_scatter(Testset_orig, it, colors, sprintf('Gaussian Mixture (%d classes)',k), fullfile(OUTFIG,sprintf('Fig_GMM_k%d.png',k)));
    catch ME
        warning('GMM failed at k=%d (%s); leaving its row as NaN.', k, ME.message);
        rle_pct(2)=NaN; rle_sd(2)=NaN; huf_pct(2)=NaN; huf_sd(2)=NaN; tt_p(2)=NaN;
        prediction_time(2)=NaN; statRuns.GMM = nan(number_of_test_sets,1);
    end

    idxH = clusterdata(Trainingset, 'Linkage','ward','SaveMemory','on','Maxclust',k);
    dict = huffmandict(symbols, hist(idxH, symbols)/size_training_set);
    Mk = fitcknn(Trainingset, idxH, 'NumNeighbors',1,'Distance','seuclidean','Standardize',1);
    t=tic; it = predict(Mk, Testset); prediction_time(3)=toc(t);
    [rr, hb] = daily_raw(it, dict, size_test_set, number_of_test_sets);
    [rle_pct(3),rle_sd(3),huf_pct(3),huf_sd(3),tt_h(3),tt_p(3)] = pcts(rr,hb,size_test_set);
    Mt = fitctree(Trainingset, idxH);
    t=tic; it = predict(Mt, Testset); prediction_time(4)=toc(t);
    [rr, hb] = daily_raw(it, dict, size_test_set, number_of_test_sets);
    [rle_pct(4),rle_sd(4),huf_pct(4),huf_sd(4),tt_h(4),tt_p(4)] = pcts(rr,hb,size_test_set);
    statRuns.Hierarchical = rr;
    save_scatter(Testset_orig, it, colors, sprintf('Hierarchical Tree (%d classes)',k), fullfile(OUTFIG,sprintf('Fig_Hierarchical_k%d.png',k)));

    idxS = spectralcluster(Trainingset, k);
    dict = huffmandict(symbols, hist(idxS, symbols)/size_training_set);
    Mk = fitcknn(Trainingset, idxS, 'NumNeighbors',1,'Distance','seuclidean','Standardize',1);
    t=tic; it = predict(Mk, Testset); prediction_time(5)=toc(t);
    [rr, hb] = daily_raw(it, dict, size_test_set, number_of_test_sets);
    [rle_pct(5),rle_sd(5),huf_pct(5),huf_sd(5),tt_h(5),tt_p(5)] = pcts(rr,hb,size_test_set);
    save_scatter(Testset_orig, it, colors, sprintf('Spectral (%d classes)',k), fullfile(OUTFIG,sprintf('Fig_Spectral_k%d.png',k)));
    Mt = fitctree(Trainingset, idxS);
    t=tic; it = predict(Mt, Testset); prediction_time(6)=toc(t);
    [rr, hb] = daily_raw(it, dict, size_test_set, number_of_test_sets);
    [rle_pct(6),rle_sd(6),huf_pct(6),huf_sd(6),tt_h(6),tt_p(6)] = pcts(rr,hb,size_test_set);
    statRuns.Spectral = rr;

    idxD = dbscan(Trainingset, 0.1, 200);
    symD = 0:max(idxD+1);
    dict = huffmandict(symD, hist(idxD+1, symD)/size_training_set);
    Mk = fitcknn(Trainingset, idxD, 'NumNeighbors',2,'Distance','seuclidean','Standardize',1);
    t=tic; it = predict(Mk, Testset); prediction_time(7)=toc(t);
    [rr, hb] = daily_raw(it+1, dict, size_test_set, number_of_test_sets);
    [rle_pct(7),rle_sd(7),huf_pct(7),huf_sd(7),tt_h(7),tt_p(7)] = pcts(rr,hb,size_test_set);
    Mt = fitctree(Trainingset, idxD);
    symD = 0:max(idxD+2);
    dict = huffmandict(symD, hist(idxD+1, symD)/size_training_set);
    t=tic; it = predict(Mt, Testset); prediction_time(8)=toc(t);
    [rr, hb] = daily_raw(it+1, dict, size_test_set, number_of_test_sets);
    [rle_pct(8),rle_sd(8),huf_pct(8),huf_sd(8),tt_h(8),tt_p(8)] = pcts(rr,hb,size_test_set);
    statRuns.DBSCAN = rr;

    Tcomp = table(pipelineNames', rle_pct, rle_sd, huf_pct, huf_sd, tt_p, prediction_time, ...
        'VariableNames', {'Pipeline','RLE_pct','RLE_std','Huffman_pct','Huffman_std','RLEvsHuff_p','PredTime_s'});
    fprintf('\n--- Tables 2 & 3 (compressed size %% of original) and Table 5 (prediction time), k=%d ---\n', k);
    disp(Tcomp);

    summary_rle(:,ki) = rle_pct; summary_huff(:,ki) = huf_pct; summary_pt(:,ki) = prediction_time;

    algoN = {'Kmeans','GMM','Hierarchical','Spectral','DBSCAN'};
    M = [statRuns.Kmeans, statRuns.GMM, statRuns.Hierarchical, statRuns.Spectral, statRuns.DBSCAN];
    pA = anova1(M, algoN, 'off');
    P = nan(5);
    for a=1:5, for b=1:5, if a~=b, [~,P(a,b)]=ttest2(M(:,a),M(:,b)); end; end; end
    fprintf('--- Table 4 (k=%d): ANOVA p = %.4f ; pairwise t-test p-values ---\n', k, pA);
    disp(array2table(P,'VariableNames',algoN,'RowNames',algoN));

    writetable(Tcomp, fullfile(OUTDIR, sprintf('Compression_PredTime_k%d.csv', k)));
    writetable(array2table(P,'VariableNames',algoN,'RowNames',algoN), ...
               fullfile(OUTDIR, sprintf('StatTest_Pairwise_k%d.csv', k)), 'WriteRowNames', true);
end
end

if RUN.accuracy
    fprintf('\n############### Table 1: classification accuracy (%d-fold CV) ###############\n', KFOLD);
    labels.Hierarchical = clusterdata(Trainingset,'Linkage','ward','SaveMemory','on','Maxclust',ACC_CLASSES);
    labels.Spectral     = spectralcluster(Trainingset, ACC_CLASSES);
    db = dbscan(Trainingset, 0.1, 200); [~,~,db] = unique(db); labels.DBSCAN = db;
    clu = fieldnames(labels);

    clfNames = {'Decision Tree','k-NN','Linear Discriminant','Quadratic Discriminant', ...
                'Naive Bayes','SVM','Ensemble','Neural Network'};
    clfFcns = { @(X,y) fitctree(X,y), ...
                @(X,y) fitcknn(X,y,'NumNeighbors',1), ...
                @(X,y) fitcdiscr(X,y,'DiscrimType','linear'), ...
                @(X,y) fitcdiscr(X,y,'DiscrimType','pseudoQuadratic'), ...
                @(X,y) fitcnb(X,y), ...
                @(X,y) fitcecoc(X,y,'Learners',templateSVM('KernelFunction','linear')), ...
                @(X,y) fitcensemble(X,y,'Method','AdaBoostM2'), ...
                @(X,y) fitcnet(X,y,'LayerSizes',10,'Activations','relu') };

    acc = nan(numel(clfNames), numel(clu));
    for cc = 1:numel(clu)
        y = labels.(clu{cc});
        for ii = 1:numel(clfNames)
            acc(ii,cc) = cv_accuracy(clfFcns{ii}, Trainingset, y, KFOLD);
        end
    end
    T1 = array2table(acc, 'VariableNames', clu, 'RowNames', clfNames);
    disp(T1);
    writetable(T1, fullfile(OUTDIR,'ClassificationAccuracy_Table1.csv'), 'WriteRowNames', true);
end

if RUN.elbow
    fprintf('\n############### Fig 9: elbow (within-cluster distance) ###############\n');
    Rc = zeros(ELBOW_KMAX,1); Re = zeros(ELBOW_KMAX,1);
    for i=1:ELBOW_KMAX
        [~,~,sc] = kmeans(Trainingset,i,'Distance','cityblock','Display','off','Replicates',n_replications);
        [~,~,se] = kmeans(Trainingset,i,'Distance','sqeuclidean','Display','off','Replicates',n_replications);
        Rc(i)=sum(sc); Re(i)=sum(se);
    end
    figure('Visible','off');
    plot(1:ELBOW_KMAX,Rc,'-.o',1:ELBOW_KMAX,Re,'-x','LineWidth',2);
    legend('City Block Distance','Euclidean Distance'); xlabel('Number of Clusters K');
    ylabel('Sum of Within-Cluster Distances'); set(gca,'FontSize',14);
    saveas(gcf, fullfile(OUTFIG,'Fig9_Elbow.png')); close(gcf);
    disp(table((1:ELBOW_KMAX)',Rc,Re,'VariableNames',{'K','CityBlock_WCSS','Euclidean_WCSS'}));
end

if RUN.calinski
    fprintf('\n############### Fig 10: Calinski-Harabasz ###############\n');
    CH_K=nan(1,CH_KMAX); CH_T=CH_K; CH_G=CH_K; CH_S=CH_K;
    for i=1:CH_KMAX
        CH_S(i) = chval(Testset, spectralcluster(Testset,i));
        id = clusterdata(Trainingset,'Linkage','ward','SaveMemory','on','Maxclust',i);
        CH_T(i) = chval(Testset, predict(fitctree(Trainingset,id), Testset));
        try
            gm = fitgmdist(Trainingset,i,'Replicates',5,'RegularizationValue',GMM_REG,'Options',statset('MaxIter',1000));
            CH_G(i) = chval(Testset, cluster(gm, Testset));
        catch ME
            warning('GMM CH failed at K=%d (%s); excluded from GMM curve.', i, ME.message);
        end
        CH_K(i) = chval(Testset, kmeans(Testset,i,'Distance','sqeuclidean','Display','off','Replicates',5));
    end
    K=1:CH_KMAX;
    figure('Visible','off');
    plot(K,CH_G/1e4,':o',K,CH_T/1e4,'-x',K,CH_K/1e4,'--+',K,CH_S/1e4,'-.d','LineWidth',2);
    legend('Gaussian Mixture','Hierarchical','K-means','Spectral'); xlabel('Number of Clusters K');
    ylabel('Calinski Harabasz Distances (x 10^4)'); title('Calinski-Harabasz Criterion'); set(gca,'FontSize',14);
    saveas(gcf, fullfile(OUTFIG,'Fig10_CalinskiHarabasz.png')); close(gcf);
    disp(table(K',CH_G',CH_T',CH_K',CH_S', ...
        'VariableNames',{'K','GMM_CH','Hier_CH','Kmeans_CH','Spectral_CH'}));
end

if RUN.dbscan_kdist
    fprintf('\n############### Fig 3: DBSCAN k-distance ###############\n');
    minpts=200; epsilon=0.1;
    kD = pdist2(Trainingset,Trainingset,'euclidean','Smallest',minpts);
    figure('Visible','off'); plot(sort(kD(end,:)),'LineWidth',2); grid on;
    title('DBSCAN k-distance graph'); xlabel(sprintf('Points sorted with %dth nearest distances',minpts));
    ylabel(sprintf('%dth nearest distances',minpts)); set(gca,'FontSize',16);
    yline(epsilon,'--r',sprintf('epsilon = %.2f',epsilon));
    saveas(gcf, fullfile(OUTFIG,'Fig3_DBSCAN_kdistance.png')); close(gcf);
    id = dbscan(Trainingset,epsilon,minpts);
    fprintf('DBSCAN: %d clusters (+ %d noise) at eps=%.2f, minpts=%d.\n', numel(unique(id(id>0))), sum(id==-1), epsilon, minpts);
end

if RUN.percentage_error
    fprintf('\n############### Fig 11: percentage reconstruction error ###############\n');
    eT_=zeros(PE_KMAX,1); eH_=zeros(PE_KMAX,1);
    for K=1:PE_KMAX
        [idtr,C] = kmeans(Trainingset,K,'Distance','sqeuclidean','Display','off','Replicates',n_replications);
        cen = zeros(K,2);
        for c=1:K, m=(idtr==c); if any(m), cen(c,:)=mean(Trainingset_orig(m,:),1); else, cen(c,:)=NaN; end; end
        [~,it]=pdist2(C,Testset,'euclidean','Smallest',1); it=it(:);
        pe = abs(Testset_orig - cen(it,:)) ./ Testset_orig;
        eT_(K)=100*mean(pe(:,1),'omitnan'); eH_(K)=100*mean(pe(:,2),'omitnan');
    end
    figure('Visible','off'); plot(1:PE_KMAX,eT_,'-o',1:PE_KMAX,eH_,'-x','LineWidth',2);
    xlabel('Number of Clusters K'); ylabel('Percentage Error (%)'); title('Percentage Error for the K-means algorithm');
    legend('Temperature','Humidity'); set(gca,'FontSize',14); grid on;
    saveas(gcf, fullfile(OUTFIG,'Fig11_PercentageError.png')); close(gcf);
    disp(table((1:PE_KMAX)',eT_,eH_,'VariableNames',{'K','Error_T_pct','Error_H_pct'}));
end

if RUN.scalability
    fprintf('\n############### Figs 12-16: scalability ###############\n');
    mu = mean(Trainingset,1); Sg = cov(Trainingset);
    nS = numel(SCAL_SENSORS); lt=zeros(nS,1); pt=zeros(nS,1); et=zeros(nS,1);
    for s=1:nS
        N=SCAL_SENSORS(s); M=N*SCAL_L;
        A = mvnrnd(mu,Sg,M) + sqrt(SCAL_NOISEVAR)*randn(M,2);
        t=tic; [~,C]=kmeans(A,5,'Distance','sqeuclidean','Display','off','Replicates',1); lt(s)=toc(t);
        B = mvnrnd(mu,Sg,M) + sqrt(SCAL_NOISEVAR)*randn(M,2);
        t=tic; [~,lb]=pdist2(C,B,'euclidean','Smallest',1); pt(s)=toc(t);
        t=tic; rle(lb); et(s)=toc(t);
    end
    line_fig(SCAL_SENSORS,lt,'Number of sensors','Learning time (s)','Learning time vs sensors',fullfile(OUTFIG,'Fig13_LearningTime.png'));
    line_fig(SCAL_SENSORS,pt,'Number of sensors','Prediction time (s)','Prediction time vs sensors',fullfile(OUTFIG,'Fig14_PredictionTime.png'));
    line_fig(SCAL_SENSORS,et,'Number of sensors','RLE encoding time (s)','Encoding time vs sensors',fullfile(OUTFIG,'Fig15_EncodingTime.png'));
    Aviz = mvnrnd(mu,Sg,SCAL_SENSORS(end)) + sqrt(SCAL_NOISEVAR)*randn(SCAL_SENSORS(end),2);
    figure('Visible','off'); scatter(Aviz(:,1),Aviz(:,2),6,'filled'); grid on;
    xlabel('Temperature (normalised)'); ylabel('Humidity (normalised)'); title(sprintf('Augmented dataset (%d sensors)',SCAL_SENSORS(end)));
    set(gca,'FontSize',14); saveas(gcf, fullfile(OUTFIG,'Fig12_AugmentedDataset.png')); close(gcf);
    Afix = mvnrnd(mu,Sg,SCAL_SENSORS(end)*SCAL_L) + sqrt(SCAL_NOISEVAR)*randn(SCAL_SENSORS(end)*SCAL_L,2);
    lK=zeros(15,1); for kk=1:15, t=tic; kmeans(Afix,kk,'Distance','sqeuclidean','Display','off','Replicates',1); lK(kk)=toc(t); end
    line_fig(1:15,lK,'Number of Clusters K','Learning time (s)','Learning time vs K',fullfile(OUTFIG,'Fig16_LearningTime_vs_K.png'));
    disp(table(SCAL_SENSORS(:),lt,pt,et,'VariableNames',{'NumSensors','Learn_s','Predict_s','Encode_s'}));
end

if RUN.compression_predtime_stats
    fprintf('\n======================= CONSOLIDATED SUMMARY =======================\n');
    fprintf('RLE compressed size (%% of original):\n');
    disp(summ_table(summary_rle, pipelineNames, K_LIST));
    fprintf('Huffman compressed size (%% of original):\n');
    disp(summ_table(summary_huff, pipelineNames, K_LIST));
    fprintf('Prediction time (s):\n');
    disp(summ_table(summary_pt, pipelineNames, K_LIST));
end
fprintf('\nAll figures saved to ./%s/ ; CSVs and this log saved to ./%s/\n', OUTFIG, OUTDIR);
fprintf('================ RunAll_OurDataset finished : %s ================\n', datestr(now));
diary off;

function [mean_rle,std_rle,mean_huff,std_huff,h,pval] = pcts(rle_runs, huff_bits, sts)
    mean_rle  = 100*(16*2*mean(rle_runs))/(sts*2*32);
    std_rle   = 100*(16*2*std(rle_runs)) /(sts*2*32);
    mean_huff = 100*mean(huff_bits)       /(sts*2*32);
    std_huff  = 100*std(huff_bits)        /(sts*2*32);
    [h,pval]  = ttest2(rle_runs, huff_bits);
end

function [rle_runs, huff_bits] = daily_raw(idx_lbl, dict, sts, nts)
    Z = reshape(idx_lbl, sts, nts);
    rle_runs = zeros(nts,1); huff_bits = zeros(nts,1);
    for i = 1:nts
        r = rle(Z(:,i));
        rle_runs(i)  = size(r{1},2);
        huff_bits(i) = numel(huffmanenco(Z(:,i), dict));
    end
end

function a = cv_accuracy(trainFcn, X, y, kfold)
    try
        cv = crossval(trainFcn(X,y), 'KFold', kfold);
        a  = 100*(1 - kfoldLoss(cv));
    catch ME
        warning('Classifier failed (%s); NaN.', ME.message); a = NaN;
    end
end

function save_scatter(XYorig, labels, colors, ttl, outfile)
    g = unique(labels); nG = numel(g);
    figure('Visible','off');
    gscatter(XYorig(:,1), XYorig(:,2), labels, colors(1:min(nG,size(colors,1)),:));
    xlabel('Temperature (Centigrades)'); ylabel('Humidity (%)');
    set(gca,'FontSize',16); title(ttl); legend(gca,'off');
    saveas(gcf, outfile); close(gcf);
end

function line_fig(x,y,xl,yl,ttl,outfile)
    figure('Visible','off'); plot(x,y,'-o','LineWidth',2);
    xlabel(xl); ylabel(yl); title(ttl); set(gca,'FontSize',14); grid on;
    saveas(gcf, outfile); close(gcf);
end

function T = summ_table(M, rowNames, K_LIST)
    T = array2table(M, 'VariableNames', arrayfun(@(k) sprintf('k_%d',k), K_LIST, 'UniformOutput', false));
    T.Pipeline = rowNames(:); T = movevars(T,'Pipeline','Before',1);
end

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

function data = rle(x)
    if iscell(x)
        i = cumsum([1 x{2}]); j = zeros(1, i(end)-1); j(i(1:end-1)) = 1; data = x{1}(cumsum(j));
    else
        if size(x,1) > size(x,2), x = x'; end
        i = [find(x(1:end-1) ~= x(2:end)) length(x)];
        data{2} = diff([0 i]); data{1} = x(i);
    end
end
