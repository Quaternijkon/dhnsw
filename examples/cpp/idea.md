未特殊声明的情况下，top-layer，L2，L1，L0指的均为最终完整的HNSW中所在的层级，若要指代up_tier中的层级时会标注出例如up_tier 的L1（即完整HNSW的L2）

two-tier HNSW:
    - up_tier: top layer to L1 layer
    - down_tier: L0 layer

parameters:
    - M：邻居数
    - N：数据集向量数
    - S：server数，机器数
    - P：分片数，分区数
    - B：每个机器上的分区数

build:
    1. up_tier:
        - 随机取1/M（M为邻居数，例如32）的数据构建up_tier，像构建一个正常的HNSW一样，构建一个正常的HNSW作为up_tier，并作为整个two-tier HNSW的top layer 到 L1 layer。
        -  取整个two-tier HNSW的L2 layer（up_tier 的L1）运行balance kmeans，得到P个聚类
    2. down_tier:
        - 根据构建L0时从L2层进入的entry_point不同，将其划分到不同的分区上，分片内部是连通的HNSW的L0 layer，分区之间没有连接。每个机器上有B个分区。（具体来说每个L2的点依据其聚类的情况都有P个之中的其中一个对应的分区，每个L1的点根据其从哪个L2进入到L1被分配到对应的分区上，L1的点并不需要分区管理，只是将其贴上这个分区的标签。而每个L0的点再根据其从哪个L1的点进入L0，根据这个L1的点所在分区的标签将这个L0的点实际划分到相应的分区中）
    最终得到一个up_tier与正常HNSW结构一致只是拓扑关系存在区别，down_tier在分区直接互相连接，分区之间完全独立组成完整HNSW的L0层的分布式HNSW索引。

search:
    1. top-layer到L2，采用efsearch=1的搜索，快速接近query。
    2. 在L1，采用efsearch=efs_1的搜索，并在搜索结果中使用α=1进行剪枝（类似在构建索引时给插入的点找连接的边的过程，例如可以将query看成要插入的点，在L1这一层就相当于给query找要连接的边，先用efconstruction搜一遍然后α=1剪一遍，剩下的就是query要连接的边。那么在这里就是剩下的就是为了搜索这个query要进入到下一层进行搜索的entry_point），在L1搜索的剩下的结果中使得每个分区最多包含一个点，然后每个分区以该分区的entry_point进入到L0进行搜索。
    3. L0的每个执行搜索的分片上采用efsearch=efs_0的搜索，最后合并所有的搜索结果，得到最终的搜索结果。