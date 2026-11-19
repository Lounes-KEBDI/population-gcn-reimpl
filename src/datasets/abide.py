from nilearn.datasets import fetch_abide_pcp


def load_abide(data_dir):
    return fetch_abide_pcp(
        pipeline='cpac',
        band_pass_filtering=True,
        global_signal_regression=False,
        derivatives='rois_ho',
        quality_checked=True,
        data_dir=data_dir
    )


if __name__ == "__main__":
    abide = load_abide('data')

    print("Nombre de sujets :", len(abide.rois_ho))
    print("Lignes du tableau phénotypique :", len(abide.phenotypic))
    print("Diagnostics :", abide.phenotypic['DX_GROUP'].value_counts())
    print("Nombre de sites :", abide.phenotypic['SITE_ID'].nunique())
    print("Dimension du 1er sujet :", abide.rois_ho[0].shape)