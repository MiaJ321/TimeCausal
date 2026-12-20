from timecausal.data_provider.data_loader import Dataset_Weather, Dataset_Finance, Dataset_Healthcare
from torch.utils.data import DataLoader

data_dict = {
    'weather': Dataset_Weather,
    'finance': Dataset_Finance,
    'healthcare': Dataset_Healthcare
}


def data_provider(args, flag, bin_edges=None):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1

    flag_upper = flag.upper() if isinstance(flag, str) else flag
    
    if flag_upper in ['TEST', 'VAL']:
        shuffle_flag = False
        drop_last = True
        if args.task_name == 'anomaly_detection' or args.task_name == 'classification':
            batch_size = args.batch_size
        else:
            batch_size = 1  # bsz=1 for evaluation
        freq = args.freq
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size  # bsz for train and valid
        freq = args.freq

    if args.task_name == 'classification':
        drop_last = args.data == 'healthcare'
        data_set = Data(
            root_path=args.root_path,
            flag=flag,
            args=args,
        )

        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            #collate_fn=lambda x: collate_fn(x, max_len=args.seq_len)
        )
        return data_set, data_loader
