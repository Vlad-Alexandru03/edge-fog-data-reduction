function [Trainingset_orig, Testset_orig, Trainingset, Testset, info] = ...
         prepare_our_dataset(datasetPath, sensorId, splitCfg)

    if nargin < 1 || isempty(datasetPath)
        datasetPath = fullfile('..', 'our_dataset.csv');
    end
    if nargin < 2 || isempty(sensorId)
        sensorId = 1;
    end
    if nargin < 3 || isempty(splitCfg)
        splitCfg = struct();
    end
    if ~isfield(splitCfg, 'size_training_set'),   splitCfg.size_training_set   = 20*24*60; end
    if ~isfield(splitCfg, 'size_test_set'),       splitCfg.size_test_set       = 60*24;    end
    if ~isfield(splitCfg, 'number_of_test_sets'), splitCfg.number_of_test_sets = 10;       end

    size_training_set   = splitCfg.size_training_set;
    size_test_set       = splitCfg.size_test_set;
    number_of_test_sets = splitCfg.number_of_test_sets;

    if exist(datasetPath, 'file') ~= 2
        error('prepare_our_dataset:fileNotFound', ...
              'Dataset not found at "%s". Edit datasetPath.', datasetPath);
    end
    opts = detectImportOptions(datasetPath, 'TextType', 'string', ...
                               'VariableNamingRule', 'preserve');
    Traw = readtable(datasetPath, opts);

    tName = sprintf('temperature_%d', sensorId);
    hName = sprintf('humidity_%d',    sensorId);
    if ~all(ismember({tName, hName}, Traw.Properties.VariableNames))
        error('prepare_our_dataset:colMissing', ...
              'Columns "%s"/"%s" not found. Available: %s', ...
              tName, hName, strjoin(Traw.Properties.VariableNames, ', '));
    end

    T_col = double(Traw.(tName));
    H_col = double(Traw.(hName));

    good  = ~(isnan(T_col) | isnan(H_col));
    T_col = T_col(good);
    H_col = H_col(good);

    Data = table(T_col, H_col, 'VariableNames', {'temperatura', 'umidade'});

    DataSetSize        = size(Data);
    number_of_samples  = DataSetSize(1);

    needed = size_training_set + size_test_set * number_of_test_sets;
    if number_of_samples < needed
        error('prepare_our_dataset:notEnough', ...
              'Not enough samples (%d). Need %d for the requested split.', ...
              number_of_samples, needed);
    end

    Trainingset_orig = table2array(Data(1:size_training_set, 1:2));
    Testset_orig     = table2array(Data(size_training_set + 1 : needed, 1:2));

    Trainingset = normalize(Trainingset_orig);
    Testset     = normalize(Testset_orig);

    info = struct();
    info.sensorId            = sensorId;
    info.temperature_column  = tName;
    info.humidity_column     = hName;
    info.number_of_samples   = number_of_samples;
    info.size_training_set   = size_training_set;
    info.size_test_set       = size_test_set;
    info.number_of_test_sets = number_of_test_sets;
    info.note = ['Index-based split as in SWAMP-main; test set normalised ' ...
                 'independently of training set (original behaviour).'];

    fprintf('[prepare_our_dataset] sensor %d | samples=%d | train=%d | test=%d (%d x %d)\n', ...
            sensorId, number_of_samples, size_training_set, ...
            size_test_set*number_of_test_sets, size_test_set, number_of_test_sets);
end
