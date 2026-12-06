"""Builds main.tex of Paper 2 in the Springer Nature (sn-jnl) format used by DDFU-Net (Annals of Biomedical Engineering):
unnumbered sections Introduction / Materials / Methods / Results / Discussion / Conclusions, back matter with Declarations.
Table bodies of the published-comparison tables are taken unchanged from ../p2/main.tex (Elsevier version, 1 Dec 2026);
underline (second best) -> italic, as in the DDFU-Net tables. DDFU reimplementation tables: tab_ddfu*.tex from gen_ddfu_tables.py."""
import os, re
H = os.path.dirname(os.path.abspath(__file__))
old = open(os.path.join(H, '../p2/main.tex')).read()


def body(label):
    """tabular rows (between the column-header \\midrule and \\bottomrule) of the table with this label in the old file."""
    i = old.index('\\label{' + label + '}'); t = old[i:old.index('\\end{tabular}', i)]
    t = t[t.index('\\begin{tabular}'):]; t = t[t.index('\n') + 1:]
    t = t.replace('{c|}', '{c}').replace('\\bottomrule', '\\botrule').replace('\\underline{', '\\textit{')
    t = t.strip()
    return t[len('\\toprule'):].strip() if t.startswith('\\toprule') else t


T = {k: body(k) for k in ('tab:data', 'tab:idrid', 'tab:ctrl', 'tab:ddr', 'tab:neg')}
T['tab:ddr'] = T['tab:ddr'].replace('(Sect.~4.3)', '(see text)')
for k, ds in (('tab:idrid', 'idrid'), ('tab:ddr', 'ddr')):     # reproduced DDFU-Net row directly below the published DDFU-Net row
    row = open(os.path.join(H, f'row_ddfu_{ds}.tex')).read().strip(); lines = T[k].split('\n')
    i = next(n for n, l in enumerate(lines) if l.startswith('DDFU-Net~\\cite{herrero2026ddfu}'))
    T[k] = '\n'.join(lines[:i + 1] + [row] + lines[i + 1:])
tab_ddfu = open(os.path.join(H, 'tab_ddfu.tex')).read().strip()
tab_boot = open(os.path.join(H, 'tab_ddfu_boot.tex')).read().strip()

doc = r'''\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}
\usepackage{graphicx}
\usepackage{multirow}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{xcolor}
\usepackage{textcomp}
\usepackage{manyfoot}
\usepackage{booktabs}
\usepackage{array}
\usepackage{makecell}
\setcounter{secnumdepth}{0}
\newcommand{\fitw}{\ifdim\width>\linewidth\linewidth\else\width\fi}
\newcommand{\pbr}{PBR-Net}
\newcommand{\posh}{PoSh-Net}
\raggedbottom

\begin{document}

\title[PoSh-Net: Point and Shape Representations for DR Lesion Segmentation]{PoSh-Net: Point and Shape Representations for Size-Specific Diabetic Retinopathy Lesion Segmentation}

\author*[1]{\fnm{Sohaib} \sur{Sulman}}\email{author-email-removed@example.org}
\author[1]{\fnm{Muhammad Atif} \sur{Saeed}}\email{author-email-removed@example.org}
\author[2]{\fnm{Akhtar} \sur{Jamil}}\email{author-email-removed@example.org}
\affil*[1]{\orgdiv{Department of Data Science and Artificial Intelligence}, \orgname{National University of Computer and Emerging Sciences}, \orgaddress{\city{Islamabad}, \country{Pakistan}}}
\affil[2]{\orgdiv{Department of Computer Science}, \orgname{National University of Computer and Emerging Sciences}, \orgaddress{\city{Islamabad}, \country{Pakistan}}}

\abstract{Diabetic retinopathy (DR) lesions span two orders of magnitude in size, from microaneurysms (MAs) of a few pixels to haemorrhages and exudates of thousands, yet segmentation networks describe all of them with the same pixel-wise output and loss. We present \posh\ (Point--Shape Network), which gives each size range its own representation on a shared SegFormer-B2 network: a point tower predicts every MA as a centre, a sub-pixel offset and a radius and renders it as a soft disc at native resolution, and one shared shape tower predicts truncated signed distance maps for haemorrhages (HE), hard exudates (EX) and soft exudates (SE), rendered as regions. Both towers read detached segmentation logits and add 0.45\,M parameters to a 27.6\,M network. On the IDRiD test set, \posh\ (three seeds) reached an MA area under the precision--recall curve (AUPR) of 53.4\% and a mean four-lesion AUPR of 71.0\%. Against an identical network without the towers, with paired image bootstrap, \posh\ was significantly better in 9 of 14 dataset--lesion pairs, including MA in IDRiD five-fold cross-validation (+3.5 points), MA, HE and EX on DDR and, without adaptation, three external sets (e-ophtha-MA +7.1, e-ophtha-EX +2.8, MAPLES-DR MA, EX and SE), and significantly worse in one (SE on DDR). Because published protocols differ, we also reimplemented DDFU-Net, the strongest published method on DDR, and scored it with our code. Under identical evaluation, \posh\ was significantly higher than all four reimplementation variants on IDRiD for MA, HE and EX (MA +12.9 to +15.5 points), and on DDR it was level in mean AUPR (43.8\% against 40.2--44.1\% at native resolution; 43.2\% against 37.5--42.4\% under the 512$\times$512 protocol of DDFU-Net), with a significant MA gain against two of the three variants.}

\keywords{Diabetic retinopathy, Lesion segmentation, Microaneurysm, Signed distance map, Keypoint rendering, External validation}

\maketitle

\section{Introduction}\label{sec:intro}
Diabetic retinopathy affects about a third of people with diabetes~\cite{wong2016nrdp,teo2021} and is graded on the International Clinical DR scale from the lesions visible on a fundus photograph~\cite{wilkinson2003icdr}. Its mildest stage is defined by microaneurysms alone, small round red dots of a few pixels, whereas haemorrhages and exudates can cover large, irregular areas. Pixel-level maps of these four lesions make a grading decision checkable and are the basis of lesion counts and areas used in screening.

The IDRiD challenge~\cite{porwal2020challenge} established MA, HE, EX and SE segmentation as a benchmark; its best MA AUPR was 50.2\%. Later networks improved the larger lesions with relation modelling (RTNet~\cite{huang2022rtnet}, which also uses vessel annotations), feature reassembly for tiny lesions (M2MRF~\cite{liu2023m2mrf}), high-resolution decoders (HRDecoder~\cite{ding2024hrdecoder}) and asymmetric dense U-Nets with a deep decoder (DDFU-Net~\cite{herrero2026ddfu}). A dual-branch U-Net that adds a boundary decoder (DB-U-Net~\cite{yin2023dbunet}) reported the highest MA AUPR on IDRiD that we found (52.5\%). Overall, published MA AUPRs lie between 30\% and 53\% on IDRiD, against more than 85\% for exudates~\cite{huang2022rtnet,ding2024hrdecoder}, and on the larger DDR dataset between 10\% and 43\% depending on the protocol~\cite{herrero2026ddfu,ding2024hrdecoder}. Pixel-level lesion annotations are available in IDRiD~\cite{porwal2018idrid}, DDR~\cite{li2019ddr} and FGADR~\cite{zhou2021fgadr}.

All of these methods treat MAs as a pixel class. An error analysis of our own segmentation transformer (see Methods) showed why this is a problem: pixel-wise losses weigh an object by its area, so a two-pixel MA hardly contributes and its extent is not constrained. Large lesions suffer from the opposite problem: their boundaries are long and irregular, and a pixel loss does not encode how far a pixel lies from the boundary. In object detection, small objects are described by keypoint heat maps with size regression~\cite{law2018cornernet,zhou2019centernet}; in organ segmentation, signed distance maps have been regressed alongside masks to make boundaries smoother and more plausible~\cite{xue2020sdf}. ConDSeg~\cite{lei2025condseg} uses three decoders for small, medium and large targets, but all of them predict pixel masks. We are not aware of a DR lesion model that assigns different output representations to different lesion sizes.

We therefore ask whether each lesion size should be described in its own way: small, round MAs as a \emph{point} with a radius, and large, irregular lesions as a \emph{shape}, the signed distance to their boundary. The main contributions of this work are:
\begin{enumerate}
\item \posh, a DR lesion segmentation network with size-specific representations: a point tower that renders each MA as a disc from a centre, an offset and a radius, and one shared shape tower that predicts truncated signed distance maps of HE, EX and SE with multi-rate context~\cite{chen2017aspp} and softmax branch attention~\cite{li2019sknet}. Both towers read detached segmentation logits, which prevented the collapse of the segmentation channel that we observed without detaching, and add 0.45\,M parameters.
\item A controlled evaluation under a dated, pre-specified protocol: every comparison is against an identical-recipe network without the towers, by paired image bootstrap, on IDRiD (official split and five-fold cross-validation), DDR~\cite{li2019ddr} and three external sets never used for training or selection (e-ophtha-MA, e-ophtha-EX~\cite{decenciere2013teleophta} and MAPLES-DR~\cite{lepetitaimon2024maples}).
\item An independent reimplementation of DDFU-Net~\cite{herrero2026ddfu} following its published description, trained on the same splits and scored with the same evaluation code as \posh, together with an analysis of the protocol dependence of published DDR numbers, the reason for the SE loss on DDR, and twelve techniques for DDR MA that did not help.
\end{enumerate}

\section{Materials}\label{sec:mat}
Table~\ref{tab:data} lists the data and its use.

\subsection{IDRiD}
The IDRiD dataset~\cite{porwal2018idrid} provides 81 colour fundus images of $4288\times2848$ pixels with pixel-level masks of MA, HE, EX and SE, split into 54 training and 27 test images. We used 44 training images for training and 10 for validation, and, in addition, a five-fold cross-validation over all 81 images (17/16/16/16/16 test images per fold, 10 validation images per fold).

\subsection{DDR}
The DDR dataset~\cite{li2019ddr} provides 757 colour fundus images with pixel-level masks of the four lesions, split into 383 training, 149 validation and 225 test images. We used the official split throughout.

\subsection{External Test Sets}
e-ophtha~\cite{decenciere2013teleophta} provides MA masks for 381 images (148 with MA) and EX masks for 82 images (47 with EX); MAPLES-DR~\cite{lepetitaimon2024maples} provides masks of all four lesions for 198 MESSIDOR images. The three external sets were used only for testing, with the five IDRiD cross-validation networks averaged and each image scaled to the IDRiD field-of-view size.

\begin{table}[!tbh]
\caption{Data and its use (official splits unless stated)}\label{tab:data}
\footnotesize
\begin{tabular}{@{}llrl@{}}
\toprule
''' + T['tab:data'] + r'''
\end{tabular}
\end{table}

\section{Methods}\label{sec:methods}

\subsection{Microaneurysm Error Analysis}\label{sec:err}
Before designing the method we analysed the MA errors of our previous segmentation network on the 60 DDR validation images that contain MAs. The network is a SegFormer-B2~\cite{xie2021segformer} with an all-MLP decoder and a high-resolution refinement head that fuses the decoder output with convolutional stems at full and half input resolution (27.6\,M parameters, below called the baseline). At a threshold of 0.5, 67\% of the false-positive MA pixels lay within three pixels of a true MA; predicted MAs were 1.55 times larger than annotated (median area ratio) with a median component IoU of 0.43. Of the false-negative pixels, 57\% belonged to MAs that were missed completely, and 30\% of all annotated MAs had a probability below 0.1 at every pixel; these were the smallest MAs.

The problem is therefore not confusion with vessels but the size of the object: pixel losses give a two-pixel MA almost no weight, and they do not care whether a blob is drawn with the correct extent. These observations motivate a point representation for MAs. For the large lesions, the same network drew correct regions but blurred their boundaries, which motivates a representation that encodes the distance to the boundary.

\subsection{PoSh-Net}
Fig.~\ref{fig:arch} shows the network. The shared segmentation network is a SegFormer-B2~\cite{xie2021segformer} with an all-MLP decoder (features $F$ at $1/4$ resolution) and a high-resolution refinement head that fuses $F$ with convolutional stems at full and half input resolution into 32-channel full-resolution features $f$; a $1\times1$ convolution on $f$ plus the upsampled decoder logits give the four segmentation logits. Two towers are added, and both read the segmentation logits through a stop-gradient, so that the tower losses cannot pull the segmentation channels towards the tower outputs.

\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{figs/fig_posh_arch.pdf}
\caption{\posh. A shared SegFormer-B2 network with a high-resolution refinement head predicts four lesion logits. The point tower (magenta) predicts a centre heat map, a sub-pixel offset and a log-radius from $f$ and the detached MA logit, and renders each MA as a disc; the shared shape tower (teal) predicts truncated signed distance maps of HE, EX and SE from $F$ and the three detached logits and renders them as regions. Each lesion probability is the average of segmentation and rendering. Example: IDRiD test image 59, three-seed ensemble}\label{fig:arch}
\end{figure*}

\subsubsection{Point Tower (MA)}
Three $3\times3$ convolution blocks ($33\to48\to48\to32$ channels) on $[f,\,\text{MA logit}]$ predict at input resolution a centre heat map $h$, an offset $o\in[-0.75,0.75]^2$ and a log-radius $\rho$ (0.049\,M parameters). The heat-map bias is initialised to a prior of 0.01, the offset layer to zero and the log-radius bias to $\log 2$.

The targets are computed for every training crop from the native-resolution MA annotation. Each connected MA component $k$ with centre $c_k$ and area $A_k$ becomes one peak of a Gaussian of width $\max(r_k/2,1)$ around its centre in the input grid, with radius $r_k=\sqrt{A_k/\pi}$ measured at native resolution and scaled to the input grid, the offset of $c_k$ from its pixel and $\log r_k$ at that pixel. Because the image is resized for the network (scale 0.40 for IDRiD, i.e.\ one input pixel covers 2.5 native pixels), the offset and the native radius carry information that a pixel mask at input resolution cannot represent.

The heat map is trained with the penalty-reduced focal loss of CornerNet and CenterNet~\cite{law2018cornernet,zhou2019centernet,lin2020focal}, the offset and log-radius with an $L_1$ loss at the true centres,
\begin{equation}
\begin{aligned}
\mathcal{L}_{\text{pbr}}={}&\frac{1}{N}\Big[-\sum_{p\in P}(1-\hat h_p)^2\log\hat h_p-\sum_{p\notin P}(1-y_p)^4\hat h_p^2\log(1-\hat h_p)\Big]\\
&+\frac{1}{N}\sum_{p\in P}\big(\|o_p-o^*_p\|_1+|\rho_p-\log r^*_p|\big),
\end{aligned}
\end{equation}
where $P$ is the set of $N$ true centres and $y$ the Gaussian target. Every MA contributes one positive term whatever its size, which is exactly the weight that pixel losses fail to give to small MAs.

At inference, peaks of $\hat h$ above 0.01 are found by $3\times3$ non-maximum suppression. Every peak $k$ with confidence $s_k$, refined centre $\hat c_k$ and radius $\hat r_k=e^{\rho}$ is drawn at native resolution as a soft disc,
\begin{equation}
R(x)=\max_k\; s_k\,\sigma\!\big((\hat r_k-\|x-\hat c_k\|)/\tau\big),\qquad \tau=0.5,
\end{equation}
where $\sigma$ is the logistic sigmoid and $\hat c_k$, $\hat r_k$ are in native pixels, and the MA probability is the blend $p_{\text{MA}}=(1-w)\,p_{\text{seg}}+w\,R$ with $w=0.5$. The rendering produces MAs with sharp, correctly sized borders at the resolution of the annotation, while the segmentation channel contributes the shapes of irregular MAs that a disc cannot describe (Fig.~\ref{fig:pbr}).

\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{figs/fig_pbr_example.png}
\caption{Microaneurysm probabilities on a DDR validation crop at native resolution (green: annotated MA contours). From left: image; baseline network; network with the point head (segmentation channel); rendered discs. The baseline draws merged, oversized blobs and misses small MAs; the rendered discs are separate, correctly sized and also mark small MAs. The example is illustrative; quantitative results are given in Table~\ref{tab:ctrl}}\label{fig:pbr}
\end{figure*}

\subsubsection{Shape Tower (HE, EX, SE)}
The decoder features $F$ are reduced to 128 channels and concatenated with the three detached large-lesion logits at $1/4$ resolution. Five parallel branches, a $1\times1$ convolution, three $3\times3$ atrous convolutions with rates 6, 12 and 18~\cite{chen2017aspp} and image pooling, each with 64 channels, are weighted by a per-pixel softmax over the branches~\cite{li2019sknet} and summed, so that every pixel can choose its context size. The result is upsampled, fused with $f$ by two convolution blocks and mapped by $\tanh$ to three signed distance maps $d_c$ (0.397\,M parameters for the tower). The targets are the signed Euclidean distances to the lesion boundary at native resolution, negative inside, truncated at 32 input pixels and normalised to $[-1,1]$. Each map is rendered as a region $R_c=\sigma(-\kappa\,d_c)$ with $\kappa=16$, and the loss for each lesion is
\begin{equation}
\mathcal{L}_{\text{shape},c}=\|d_c-d^*_c\|_1+\mathrm{BCE}(R_c,y_c)+\mathrm{Dice}(R_c,y_c),
\end{equation}
so that the distance is learnt everywhere within the truncation band and the rendered region is matched to the mask.

\subsubsection{Total Loss and Output}
The segmentation output keeps its own loss, a class-weighted cross-entropy (weights 3, 1.5, 1 and 1 for MA, HE, EX and SE) combined with Dice and focal Tversky terms~\cite{abraham2019focaltversky} ($\alpha=0.3$, $\beta=0.7$). The total loss is $\mathcal{L}=\mathcal{L}_{\text{seg}}+0.5\,\mathcal{L}_{\text{pbr}}+0.5\sum_{c\in\{\text{HE,EX,SE}\}}\mathcal{L}_{\text{shape},c}$, and the output probability of every lesion is $p_c=0.5\,p_{\text{seg},c}+0.5\,R_c$; the weight 0.5 was fixed before any test result.

\subsection{Training and Inference}
All networks were initialised from SegFormer-B2 weights pretrained on ADE20K (no retinal data) and trained on $512\times512$ crops with AdamW (learning rate $6\times10^{-5}$, ten times higher for the new layers, weight decay $10^{-4}$, cosine schedule), batch size 4, for 30 epochs; half of the crops were centred on an MA, and augmentation included scaling, flips, rotation and colour jitter. IDRiD images were resized by 0.40 and DDR images by 0.58. On DDR, whose MA and SE annotations are incomplete, an image without any annotated MA or SE pixel was left out of that channel's loss terms (partial-label loss). The final-epoch weights were used without epoch selection; ensembles average the probabilities and renderings of three seeds. Inference uses $512\times512$ tiles with 25\% overlap, Gaussian blending and flip averaging for the segmentation output; all scores are computed at native resolution. A larger ensemble was selected per lesion on validation data only (IDRiD: three or six \posh\ networks trained on the same 44 images, at one or two input scales; DDR: three or four networks), and its test set was scored once (``validation-selected ensemble'').

\subsection{Reimplementation of DDFU-Net}\label{sec:ddfu}
Published DDR numbers depend strongly on the evaluation protocol (see Results), and the best published DDR method, DDFU-Net~\cite{herrero2026ddfu}, scores images resized to $512\times512$ without stating how the AUPR is aggregated. To compare under identical conditions, we reimplemented DDFU-Net following its published description and trained it on the same splits as \posh. The model is a multi-task dense U-Net with five encoder and seven decoder blocks. An encoder block applies a $3\times3$ convolution, a $3\times3$ convolution on the concatenation of input and first output, and a $1\times1$ convolution on all three, each followed by batch normalisation and ReLU, and then $2\times2$ max pooling. A decoder block applies a stride-2 transposed convolution, concatenates the encoder skip and repeats the dense pattern with 64 filters; the last two decoder blocks refine at full resolution without skip connections and with a residual connection. A $1\times1$ convolution and a softmax give five classes (background, EX, SE, HE, MA). Images were cropped to the field of view, resized to $512\times512$ and scaled to $[0,1]$; augmentation used scaling by 0.8--1.2 in steps of 0.1, rotation by multiples of $90^\circ$ and Gaussian noise, with 12,768 (DDR) and 1,107 (IDRiD) training samples per epoch as in the original. Training used categorical cross-entropy, Adam (learning rate $10^{-4}$, batch size 2), learning-rate reduction by 0.1 on a validation-loss plateau of three epochs, early stopping after ten epochs without improvement and the weights with the lowest validation loss.

The published description leaves the number of encoder filters open: its architecture table lists 128 filters in every encoder block, whereas the text describes filters that double from block to block, and the reported 77.4\,M parameters are matched by neither reading exactly. We therefore trained three variants: filters doubling from 64 to 1024 with a 2048-filter bottleneck (87.4\,M parameters; our main variant), 128 filters in every encoder block as in the table (3.4\,M), and filters doubling from 128 to 2048 without an extra bottleneck (116.7\,M). On IDRiD, where the original work validated on a random 10\% of the 54 training images, we additionally trained the main variant on such a split (49 training and 5 validation images, numpy seed 0). Every variant was trained with three seeds, and the three-seed probability average was scored with the evaluation code used for \posh, both at native resolution (probabilities resized to the native frame) and under the $512\times512$ protocol of DDFU-Net (masks resized to $512\times512$). Differences from the published numbers can come from details that the description does not specify; we report our numbers as those of a reimplementation.

\subsection{Protocol and Metrics}\label{sec:protocol}
Every experiment was pre-registered in a dated log before its test result was read; choices (variants, ensembles, thresholds) were made on validation data only, and test sets were scored once. Each \posh\ result is compared with an identical-recipe control without the towers and, where available, with \pbr, our earlier model that has the point tower only. Differences use a paired image bootstrap (2000 resamples, seed 0) and are called significant when the 95\% interval excludes zero; no correction for multiple comparisons is applied. The primary metric is the AUPR, pooled over all pixels of all test images (2000 thresholds), as in the IDRiD challenge. IoU and Dice are pooled at a fixed threshold of 0.5 on IDRiD and at a per-lesion threshold chosen on the DDR validation images for DDR. Published rows are copied from the original papers; their protocols differ.

\section{Results}\label{sec:res}

\subsection{Comparison with Published Methods on IDRiD}\label{sec:idrid}
\begin{sidewaystable}
\caption{Comparison results on the IDRiD test set (27 images): AUPR, IoU and Dice (\%). Published rows from DDFU-Net~\cite{herrero2026ddfu} (Table~7, including the challenge entries~\cite{porwal2020challenge}), HRDecoder~\cite{ding2024hrdecoder} and DB-U-Net~\cite{yin2023dbunet}; protocols differ. Ours: trained on the 44 IDRiD training images only; \posh\ IoU and Dice at threshold 0.5, \pbr\ at thresholds chosen on validation}\label{tab:idrid}
\scriptsize\setlength{\tabcolsep}{1.2pt}
\begin{tabular*}{\textheight}{@{\extracolsep\fill}lccccccccccccccc@{}}
\toprule
''' + T['tab:idrid'] + r'''
\end{tabular*}
\footnotetext{Results marked in bold are the highest ones while those in italic are the second highest ones. $^\dagger$Our pre-specified final model: ensemble of eleven \pbr\ networks at two input scales plus single-lesion specialists for HE and EX, fixed on validation before the test was read. $^\ddagger$Our reproduction of DDFU-Net following its published description (filters 64$\to$1024 with bottleneck, three-seed ensemble), trained on the same images as our models and scored with our evaluation code at native resolution; IoU and Dice at the threshold chosen on validation. Not ranked; details in the section Reimplementation of DDFU-Net.}
\end{sidewaystable}

Table~\ref{tab:idrid} compares \posh\ with published methods. \posh\ reached an MA AUPR of 53.4\%, ahead of DB-U-Net (52.5\%), HRDecoder with a ConvNeXt backbone (50.3\%) and the challenge winner (50.2\%), and the second-highest EX IoU and Dice. Its mean AUPR over the four lesions (71.0\%) is level with HRDecoder (71.3\%) and RTNet (70.8\%), which uses additional vessel annotations. The published DDFU-Net numbers are clearly higher for HE and SE but lower for MA (39.2\%), so the two methods appear strong at opposite ends of the lesion-size range; our reimplementation of DDFU-Net does not reproduce the published HE and SE values (see below). Against \pbr\ with the same three-seed ensemble, \posh\ improved HE by 0.9 (95\% CI 0.1 to 2.0) and EX by 2.1 (1.1 to 3.2) points at an equal MA AUPR, and lost 3.6 points in SE ($-7.3$ to 1.1, not significant). Our pre-specified final ensemble (eleven networks plus specialists, fixed on validation before the test was read) reached the highest MA AUPR (56.1\%), the highest mean AUPR (73.0\%), the highest MA IoU (37.4\%) and the highest EX IoU and Dice (69.1\% and 81.8\%) of all methods in Table~\ref{tab:idrid}. Because this gain comes from ensembling and specialists, all controlled comparisons below use three-seed models.

\subsection{Controlled Comparisons: Cross-Validation, DDR and External Sets}\label{sec:ctrl}
\begin{table*}[!t]
\caption{\posh\ against an identical network without towers (Control) and against \pbr\ (point tower only): pooled AUPR (\%) and paired differences with 95\% bootstrap CI. IDRiD CV: all 81 images, each tested by the fold model that did not train on it. External sets: average of the five IDRiD CV models, no adaptation. DDR: three-seed ensembles for \posh; Control and \pbr\ one seed}\label{tab:ctrl}
\scriptsize\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
''' + T['tab:ctrl'] + r'''
\end{tabular}}
\footnotetext{Bold: best of the three. $^*$: 95\% CI excludes zero.}
\end{table*}

Table~\ref{tab:ctrl} gives the controlled comparisons. Across the fourteen dataset--lesion pairs, \posh\ was significantly better than the control in nine, not significantly different in four and significantly worse in one. The MA gain was consistent on every dataset: +3.5 points in IDRiD cross-validation, +2.6 on DDR, +7.1 on e-ophtha-MA and +3.3 on MAPLES-DR, the last two without any adaptation to their cameras. For the large lesions the shape tower helped on DDR (HE +4.7, EX +3.7) and on the external sets (e-ophtha-EX +2.8, MAPLES-DR EX +3.5 and SE +3.7), while on IDRiD cross-validation HE, EX and SE were unchanged. Against \pbr, \posh\ was better for HE and EX on IDRiD and for MA on DDR, and \pbr\ remained better for MA and EX on MAPLES-DR ($-3.9$ and $-1.1$); the two models therefore differ mainly through the shape tower.

\subsection{Comparison with Published Methods on DDR}\label{sec:ddr}
\begin{sidewaystable}
\caption{Comparison results on the DDR test set (225 images): AUPR, IoU and Dice (\%). Published rows from DDFU-Net~\cite{herrero2026ddfu} (Table~6) and HRDecoder~\cite{ding2024hrdecoder}, as reported. Ours at native resolution, AUPR pooled over all test images; \posh\ IoU and Dice at per-lesion thresholds chosen on the DDR validation images. The two last blocks score the same networks with the eleven-threshold AUPR of the M2MRF and HRDecoder code and with a per-image evaluation (metrics averaged over the images that contain the lesion); per-image IoU and Dice of \posh\ at the validation thresholds, of the control at 0.5}\label{tab:ddr}
\scriptsize\setlength{\tabcolsep}{1.2pt}
\begin{tabular*}{\textheight}{@{\extracolsep\fill}lccccccccccccccc@{}}
\toprule
''' + T['tab:ddr'] + r'''
\end{tabular*}
\footnotetext{Results marked in bold are the highest ones while those in italic are the second highest ones. $^\ddagger$Our reproduction of DDFU-Net following its published description (filters 64$\to$1024 with bottleneck, three-seed ensemble), trained on the same images as our models and scored with our evaluation code at native resolution; IoU and Dice at the threshold chosen on validation. Not ranked; details in the section Reimplementation of DDFU-Net.}
\end{sidewaystable}

On DDR (Table~\ref{tab:ddr}), \posh\ improved MA, HE and EX over our control. Under our strict primary metric (pooled, 2000 thresholds, native resolution) its MA AUPR (19.0\%) is below M2MRF, HRDecoder and the published DDFU-Net value, and its SE AUPR fell to 36.6\%. Under the protocol of each published row the picture changes: with the eleven-threshold AUPR of the HRDecoder code, its HE AUPR (56.6\%) is above HRDecoder and all M2MRF variants; with a per-image evaluation, it has the highest MA IoU and Dice, the highest HE AUPR and an EX AUPR equal to the best. Two factors explain most of the gap under the primary metric, and neither is specific to \posh.

\textbf{Per-image evaluation.} DDR lesions are annotated incompletely: only 124 of the 225 test images have an annotated MA and 42 an annotated SE, and most confident false positives fall in images without any annotation of that lesion. Pooled metrics therefore penalise correct detections in unannotated images. We therefore additionally evaluate per image, averaging AUPR, IoU and Dice over the images that contain the lesion. Under this evaluation \posh\ reached an MA AUPR of 40.1\%, the highest MA IoU (25.8\%) and Dice (38.8\%) in Table~\ref{tab:ddr}, the highest HE AUPR (58.0\%), an EX AUPR equal to the best (64.8\%) and an SE AUPR of 56.0\%; the control rose from 16.4\% to 35.4\% MA AUPR, which shows how strongly the pooled score depends on the unannotated images. The eleven-threshold AUPR of the M2MRF and HRDecoder code is also optimistic for poorly separated outputs (our control MA: 16.4\% with 2000 thresholds, 28.4\% with eleven).

\textbf{Incomplete annotations.} 56\% of our confident false-positive MA pixels lie in DDR test images without any MA annotation; on the annotated images alone the MA AUPR roughly doubles. The SE loss of \posh\ on DDR appeared only on the test set (DDR validation SE AUPR 63.3\% against 50.9--63.1\% for the alternatives), and it did not occur on IDRiD or on MAPLES-DR, where \posh\ improved SE by 3.7 points; at a threshold of 0.5 the blended SE probability never exceeded 0.5 on DDR, which indicates a calibration shift of the shape rendering between the DDR splits rather than a ranking failure.

\subsection{Reimplemented DDFU-Net under Identical Evaluation}\label{sec:ddfures}
\begin{sidewaystable}
\caption{DDFU-Net reproduced by us and \posh\ scored with the same evaluation code (three-seed ensembles; AUPR, \%). Native: probabilities at the native image resolution, pooled AUPR; 512: masks and probabilities at $512\times512$ as in DDFU-Net, pooled AUPR; per-image: mean over lesions of the AUPR averaged over the images that contain the lesion (native)}\label{tab:ddfu}
\scriptsize\setlength{\tabcolsep}{1.2pt}
\begin{tabular*}{\textheight}{@{\extracolsep\fill}lccccccccccc@{}}
\toprule
 & \multicolumn{5}{c}{Native, pooled} & \multicolumn{5}{c}{$512\times512$, pooled} & Per-image \\
Method & MA & HE & EX & SE & mean & MA & HE & EX & SE & mean & mean \\
\midrule
''' + tab_ddfu + r'''
\botrule
\end{tabular*}
\footnotetext{$^a$As reported in~\cite{herrero2026ddfu} (Tables~7 and~6), images resized to $512\times512$; the aggregation of the AUPR (pooled or per image) is not stated. The validation-selected \posh\ ensemble is the only \posh\ model scored under the $512\times512$ protocol. Bold: highest value in each column among the rows scored with our code.}
\end{sidewaystable}

\begin{table*}[!t]
\caption{Paired image bootstrap: validation-selected \posh\ ensemble minus each reproduced DDFU-Net variant (three seeds), pooled AUPR at native resolution, difference in points with 95\% CI}\label{tab:ddfuboot}
\scriptsize\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccc}
\toprule
Dataset & DDFU-Net variant & MA & HE & EX & SE \\
\midrule
''' + tab_boot + r'''
\botrule
\end{tabular}}
\footnotetext{Bold with $^*$: 95\% CI excludes zero (positive: \posh\ higher).}
\end{table*}

Table~\ref{tab:ddfu} scores the reimplemented DDFU-Net and \posh\ with the same code. On IDRiD, the reimplementation reproduced the published MA AUPR (39.0--41.6\% against 39.2\%) but not the published HE and SE values (62.1--65.8\% and 53.2--64.1\% against 75.1\% and 86.3\%), whereas its EX AUPR was higher than published (81.9--85.0\% against 66.1\%). \posh\ was higher than every variant for every lesion, by 12.9 to 15.5 MA points, and the differences were significant for MA, HE and EX against all four variants (Table~\ref{tab:ddfuboot}); SE, with 14 test images that contain it, was higher but not significantly. The choice of training split and of encoder filters changed the reimplementation by at most 4.0 points in mean AUPR.

On DDR, the per-image AUPR of the reimplementation (53.0--54.5\% mean) was close to the published values (54.9\% mean); for the main variant HE, EX and SE were within 3 points of the published numbers (57.5\%, 66.2\% and 58.4\% against 56.6\%, 64.7\% and 55.7\%) and MA was 36.0\% against 42.5\%. This is consistent with a per-image aggregation of the published DDR numbers, although we cannot confirm it. The pooled MA AUPR of the reimplementation was 14.7--16.2\%. Under identical evaluation, \posh\ and DDFU-Net were level: the mean pooled AUPR at native resolution was 43.8\% for the validation-selected \posh\ ensemble against 44.1\%, 40.2\% and 43.8\% for the three variants, and under the $512\times512$ protocol 43.2\% against 41.6\%, 37.5\% and 42.4\%. \posh\ was higher for MA against all three variants (significant against two; $+2.7$ points, CI $-0.1$ to 5.5, against the third), and the variants with doubling filters were higher for SE, not significantly.

\subsection{What Did Not Help for DDR Microaneurysms}\label{sec:neg}
Because DDR MA is the weakest result, we tested twelve techniques under the same protocol (Table~\ref{tab:neg}). Only the point representation and seed ensembling helped consistently; partial-label training helped slightly, whereas initialisation from IDRiD, full-resolution training, specialist heads and the point tower applied to large lesions did not.

\begin{table}[!tbh]
\caption{Techniques for DDR MA (test, 225 images; pooled and per-image AUPR, \%). One seed unless stated}\label{tab:neg}
\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcc}
\toprule
''' + T['tab:neg'] + r'''
\end{tabular}
\end{table}

\subsection{Qualitative Results}
Fig.~\ref{fig:boxes} shows the lesion components of an IDRiD test image, one column per lesion, with annotated components in green and predicted components in blue. Most MAs are found with a box of the right size, and the large-lesion boxes follow the annotated regions; the remaining errors are small MA-like dots and exudate fragments at region borders.
\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{figs/fig_posh_boxes.pdf}
\caption{Lesion components on IDRiD test image 59 (\posh, three seeds, display threshold 0.5). Green: bounding boxes of annotated connected components; blue: of predicted components. Top: whole image (box sizes enlarged for visibility); bottom: zoom on the window with most annotated pixels of each lesion (white dashed box)}\label{fig:boxes}
\end{figure*}

\section{Discussion}\label{sec:disc}
The central finding is that giving each lesion size its own representation helps where pixel losses are weakest. The point tower raised the MA AUPR on every dataset we tested, including two external sets from other cameras, and the shape tower raised HE and EX on DDR and EX and SE on MAPLES-DR, at a cost of 0.45\,M parameters. Detaching the tower inputs was necessary: in our earlier experiments without it, the segmentation channel of a lesion collapsed when a point tower was trained on it. The two towers are independent of the backbone and could be added to other segmentation networks.

The reimplementation of DDFU-Net shows how much a comparison with published numbers depends on the evaluation. On DDR, the published DDFU-Net values are far above \posh\ for MA under our primary metric (42.5\% against 19.0\%), but the same network scored with the same code as \posh\ reached a pooled MA AUPR of only 14.7--16.2\%, and its per-image AUPR came close to the published numbers. Under identical evaluation the two methods were level in mean AUPR on DDR, with \posh\ higher for MA, and \posh\ was clearly higher on IDRiD. Our reimplementation did not reproduce the published IDRiD HE and SE values; the original description leaves several details open (the number of encoder filters, the validation images and the aggregation of the AUPR), and we cannot determine which of them, if any, explains the difference. For this reason we report the published rows unchanged next to the reimplementation and draw our conclusions from the comparison under identical evaluation.

The study has limitations. The IDRiD test set has 27 images, and several selections rest on ten validation images; the cross-validation over all 81 images and the external sets partly address this. The SE loss on DDR shows that the shape rendering can be miscalibrated under a split shift, even when validation does not reveal it. The comparison with DDFU-Net rests on a reimplementation, not on the original code or weights, and only the validation-selected \posh\ ensemble was scored under the $512\times512$ protocol. The bootstrap is at image level because the datasets provide no patient identifiers, and the comparisons are not corrected for multiple testing.

\section{Conclusions}\label{sec:conc}
This paper presented \posh, a DR lesion segmentation network that describes microaneurysms as rendered points and haemorrhages and exudates as rendered signed distance shapes on a shared network. It reached an MA AUPR of 53.4\% on IDRiD, improved over an identical network without the towers in nine of fourteen controlled comparisons, including three external sets, with one loss (SE on DDR) that we traced to calibration under incomplete annotations, and, scored with the same code as a reimplemented DDFU-Net, was higher on IDRiD and level on DDR with a higher MA AUPR. Future work will calibrate the shape rendering across domains and test the towers on other backbones.

\backmatter

\bmhead{Acknowledgements}
This work is part of the MS thesis ``CUA-Net: A Clinically Guided Uncertainty-Aware Network for Multimodal DR Segmentation'', FAST-NUCES, Islamabad.

\section*{Declarations}

\textbf{Funding} [To be completed by the authors.]

\textbf{Conflict of interest} The authors have no conflict of interest to declare.

\textbf{Ethics approval} This study used only public, de-identified datasets (IDRiD, DDR, e-ophtha, MAPLES-DR); no new data were collected.

\textbf{Data availability} All datasets are publicly available from their original sources.

\textbf{Code availability} Code, splits, trained models, the DDFU-Net reimplementation and the dated pre-registration log will be released on acceptance.

\bibliography{references}

\end{document}
'''
open(os.path.join(H, 'main.tex'), 'w').write(doc)
print('written', len(doc))
