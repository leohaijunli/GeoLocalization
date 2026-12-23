"""Fixed known-region cases and land-cover rules for the LTC comparison."""

from dataclasses import dataclass


STEP = 50  # One visual query per second from the 50 Hz camera.
MAP_CRS = "EPSG:25832"


@dataclass(frozen=True)
class Terrain:
    name: str
    codes: tuple[str, ...]
    minimum: float
    continuous_urban_limit: float | None = None


FOREST = Terrain("forest", ("311", "312", "313"), .95)
SUBURB = Terrain("suburb", ("112",), .50, continuous_urban_limit=.10)
URBAN = Terrain("urban", ("111",), .60)
WATER = Terrain("water", ("511", "512"), .60)
TERRAINS = {terrain.name: terrain for terrain in (FOREST, SUBURB, URBAN, WATER)}


@dataclass(frozen=True)
class MapTile:
    east: int
    north: int
    dop_date: str
    dop_sha256: str
    dsm_sha256: str

    @property
    def dop_file(self):
        return f"dop10rgbi_32_{self.east}_{self.north}_1_nw_2023.jp2"

    @property
    def dsm_file(self):
        return f"bdom50_32{self.east}_{self.north}_1_nw_2025.laz"


@dataclass(frozen=True)
class ForestCase:
    name: str
    campaign: str
    first: int
    last: int
    chunk: int
    bounds: tuple[int, int, int, int]
    tiles: tuple[MapTile, ...]
    terrain: Terrain = FOREST

    @property
    def base(self):
        return f"https://ltc.cvg.cit.tum.de/{self.campaign}/"

    @property
    def frame_ids(self):
        return range(self.first, self.last + 1, STEP)

    @property
    def blackout(self):
        return self.first + 6 * STEP, self.first + 9 * STEP

    def validate_timeline(self, rows):
        if [row["frame"] for row in rows] != list(self.frame_ids):
            raise ValueError("Missing, duplicate or out-of-order LTC query frames")
        t = [row["timestamp_us"] for row in rows]
        if any(not 999_000 <= b - a <= 1_001_000 for a, b in zip(t, t[1:])):
            raise ValueError("Inconsistent camera timestamps for the fixed LTC case")


ORIGINAL = ForestCase("forest01", "2022-02-23-11-45-35", 109500, 110150, 6,
                      (358100, 5614600, 358900, 5615700), (
    MapTile(358, 5614, "2023-03-02", "27b8a445adbc94e8806b606ebbf937ac4d18b210bd919dacc55646cdbd77bba3",
            "de32d176610d6fcba04cdeecf02f89cb8c45eb009f28ee93c5c7c867394931ee"),
    MapTile(358, 5615, "2023-03-02", "af1969059bdd6367fef8244c9bd02788eb96ad02d4a2d8d0c4546c5358f2e5b5",
            "a56f156bcf8d545bf4b47be6ae3c9c892cfe828792762b0dcaa2aea5c9ad0f7a"),
))
SUMMER = ForestCase("forest02", "2022-06-14-10-16-48", 341800, 342450, 24,
                    (458250, 5663550, 459550, 5664950), (
    MapTile(458, 5663, "2023-05-31", "4b24cfdaa00bda7f496f1b3f32381dbf43dbef23c69d48275fdd34064074873b",
            "526724b46c214a21ff940e44f707bf9ba3c1a361ce06022ff8e21bd5b7a315cf"),
    MapTile(458, 5664, "2023-05-31", "9eea3b128529cb58c2c2cc42dc28d44ecd0c5607e3127f79dc211806a71e7c41",
            "e52530a67b1dbadfddfb50d87d21c1c155f07da67f03121b30364d66e1cbce16"),
    MapTile(459, 5663, "2023-05-31", "b3cbce0aa0efa37fa70e8f9b0a660d8200cf6ec1cf870f74088bc92bc06978a3",
            "98c22961dec8d4f8470cfb2849da44dbb14dc7c1fe940d4443be140bc246c82a"),
    MapTile(459, 5664, "2023-05-31", "5aba282ca59917b2781cee6e2120fa74e907283735562f97c1efb7aabb27a1a0",
            "db2ea5ec08d33c3461648008d0a635b755aba5782c4af11d82078956f29319b8"),
))
AUTUMN = ForestCase("forest03", "2022-10-19-14-14-59", 410700, 411350, 36,
                    (399400, 5632700, 400500, 5633800), (
    MapTile(399, 5632, "2023-04-30", "000b66895d1dec0682c2cad7b1c06d978b2d5bd7f2a0c976f4eef3aaa1ae2951",
            "170469a13ba5f166ddf0b94a717d628f23b51ed1924bd8da1aee5af0422c4aa2"),
    MapTile(399, 5633, "2023-04-30", "fffd88b1a056105749136e84d5548797eb49ee8dede935ede077a5ec6522ba9c",
            "09ef6193bac57e307f5051c0d3ef8e94c3905218322ea707d42f0563b3e4e356"),
    MapTile(400, 5632, "2023-04-30", "61530e22a326b2f0117226e900b6d0ce709ad1e75fb35885543286c873c9d706",
            "40f96f17e4ccb2e5884b4618bdb89954bc50a0ade0606667d7bcb344af7a8901"),
    MapTile(400, 5633, "2023-04-30", "e9a2358a4ca20e864597e480b00ab3f079271dc0f889dd6db235bb8e68256eb5",
            "2554e66f46564191646217e60b941e6e8c8570eab71924836fcb2a1d365d0112"),
))
SUBURB_CASE = ForestCase("suburb01", "2024-01-29-12-31-01", 177300, 177950, 14,
                         (374250, 5671150, 375350, 5671950), (
    MapTile(374, 5671, "2023-03-02", "2cab6288e931e1ab2e51693fa79ede749b8181bf9fe2be60ff3e47e624fb1f72",
            "f198075e4600d960762a7eb9ffac601ce42a2e1a977faaf93fa0d309b78806ed"),
    MapTile(375, 5671, "2023-03-02", "45e5b339bca8ea22311725b3d56639a20ea03fd72fb43db84fc4a2e16b9ff822",
            "186846e64b2ff282f95fef85607b3c05f5eb6d86b3e8021a8d49520eecf30feb"),
), SUBURB)
URBAN_CASE = ForestCase("urban01", "2024-01-29-12-31-01", 166400, 167050, 13,
                        (365400, 5670100, 366500, 5670900), (
    MapTile(365, 5670, "2023-03-02", "71f13441909278c4a3e902c345b0b9edc66f3eda2815749df1d3a92958c8fbe9",
            "8f8fd8485f9a3d5b3ba91acecbf4813e453dbedfdf97c637fe72f0c765bcf42e"),
    MapTile(366, 5670, "2023-03-02", "d454bdecefe26f356e15886a6d4f42880be68ce170a174287b710c7103b8aac8",
            "302c2975ee45b3631b6dd540a59ed0953908298a91e14498c046bb9c7f38c597"),
), URBAN)
WATER_CASE = ForestCase("water01", "2022-10-19-14-14-59", 153650, 154300, 11,
                        (346600, 5667700, 347700, 5668500), (
    MapTile(346, 5667, "2023-06-01", "9edc2f0363882ec65f8adf9f3cf6fd408f25568931a6f2a1ba6af7fa7676b59e",
            "b3a769a25df56e1112eb80674eab20517aaa2c30ee2177f70bede3f12a4c98bb"),
    MapTile(346, 5668, "2023-06-01", "ca461e12d63db85571a9a623f8be2cda47213426d97cef5f12a5d0590058e01e",
            "6de2233feb8623090a5a79da286f3067b3ffa8adc763f6d46bfe49c98af903d2"),
    MapTile(347, 5667, "2023-06-01", "d8e23334882090107598553b3a59c13d687bfc9131cca0feed1765a4c6eb8959",
            "cc9b50a58c436540cc47000c4357fadecdaf20192e47e0d184579b190ee4b621"),
    MapTile(347, 5668, "2023-06-01", "7e7ad05c4deec1361b450564ea8595df25bca204e19ead3f34f158d3678a39dd",
            "ff9115f7c6b4e0ab1f6c1d72333603ede29ebd454be62263f904d7eec5d824d8"),
), WATER)
RANDOM_SUBURB = ForestCase("random-suburb01", "2022-10-19-14-14-59", 175800, 176450, 13,
                           (362950, 5669750, 364050, 5670550), (
    MapTile(362, 5669, "2023-03-02", "a83cbd91f47999a0b505edbb19a73f3be8c3cd3667bda90a6c745a4a23b3644b",
            "48948191333681e55402d725b4fa7bb33cbcf8cd83ecff637f32df38c4551867"),
    MapTile(362, 5670, "2023-03-02", "0438d5e626a09024a4efbb71c876b04756416077a29bef6c93257d528044695c",
            "0076896da3126712a244c288d2c514a06b1b1305205a40bca7ed2e067e7b2587"),
    MapTile(363, 5669, "2023-03-02", "79b193f48364780b8bb9e03a0aa49f42062879b74913a5373c4e56cc5999f85d",
            "e61a957f2cbd998d4be9c67f5ffdc57c2cc9eeca44722a55758383f21574149a"),
    MapTile(363, 5670, "2023-03-02", "a3d865f9a8f54fcb823caff72afb1d859abbf4a7ab9311f9f688696297525089",
            "dabc13a470a5194c2ddd12288675f4495cac48a2ef4a4e34f185acb70ed0736d"),
    MapTile(364, 5669, "2023-03-02", "610d4a9af7127e3433f9143adbbcefce6d6cb813abecfaf9eff25087c1496c5b",
            "d231ea551e7d4945cda3c3aeb55e9a0925372bb4f91182096a409e9f9d0d566a"),
    MapTile(364, 5670, "2023-03-02", "33a3ff4f8b26a94ec9dc86969301be36f8f9b7b17409a6c6da4a230ed78c81f9",
            "9d71555c2a8aafad45a2414e30e30c8518388630b2e4edfe346fa25a7f4c6353"),
), SUBURB)
RANDOM_URBAN = ForestCase("random-urban01", "2022-02-23-11-45-35", 95000, 95650, 5,
                          (364950, 5621600, 366550, 5623200), (
    MapTile(364, 5621, "2023-03-02", "41a1bf04ba76a23c1282a7b88707227adc5063ab0928ea066df0545ab0633e0e",
            "67ffaf9ada9823d546e6da0173c3f8eef6534c9af9d5f8d21919c49fa5358e35"),
    MapTile(364, 5622, "2023-03-02", "056eb53a3310225345b7bbdd88658e4932c137304490cfc59b37a302e6da2b63",
            "1ebe395c13124046d076027582483d10bc5f7e1855a42b688158b1f3fc9a7297"),
    MapTile(364, 5623, "2023-03-02", "aacc92e90f38ae9cb14d50bca3f4ec6ca9b020ee237eee7296ec9347ef6371cd",
            "a7e02efb9c71f3648f111a7769e202bbe80a657d577d5819f6d895da72829e05"),
    MapTile(365, 5621, "2023-03-02", "746a29334bd7ac6757a962585521f4ae44d8aa0e510bc6b15c4d1fbc507209f7",
            "1af579c10150abbe2928077efc60487c5dfb525d339131178da4a4dad7138db1"),
    MapTile(365, 5622, "2023-03-02", "bc4dc205d93ade591022b826c4540948934dd1f061e42665d15cc387154c5f0e",
            "1a0440882e67a0a020a8c7655c3c9a5a4a4156dc6cd41e1415ff07b60f232a65"),
    MapTile(365, 5623, "2023-03-02", "fd23c8e476a1b02d402fb14eb266549d799f5b44a3eda7395a55140157468e89",
            "fee59f67051a0a772466c868828ef7417926ef6b42a160fa9fec61eb116240a6"),
    MapTile(366, 5621, "2023-03-02", "831c4833552b671039af55ef03dbe9efbf1d844daf01bd85bb491b85d7403765",
            "cf7a6d7d9e7a86f2e5c000c26dd53084a2635a8cb19926c4afeb54ee0697ab41"),
    MapTile(366, 5622, "2023-03-02", "4f319c69b6787bea409af9167e43d907abb8d619bee094e5da37933dd5b126be",
            "768976900d0a2dd55c09ea264a53ad0bc311e84409ca8008d57dcef03826e38d"),
    MapTile(366, 5623, "2023-03-02", "83308aec2aa2bc1699b15b6f76b565433b9152ffce03cbe28d6eff5787ec8412",
            "ebb321dee900126389f0297a46c2cd8c282b2fb6b88aff6008043acd3e480af3"),
), URBAN)
FOREST_LONG_TERRAIN = Terrain("forest", FOREST.codes, 0.70)
FOREST_LONG = ForestCase("forest_long_31s", "2022-02-23-11-45-35", 109500, 111050, 6,
                         (357850, 5613850, 359050, 5615850), (
    MapTile(357, 5613, "2023", "67a584736b0f0dedb996bb9d17e1acd6002d1e72912c9e348290f65c5b839a62",
            "7e5fec2109900c2f13ce618153859073fe9a1c27ce332b15aa6a8b9426d3854a"),
    MapTile(357, 5614, "2023", "bc1dfe087c0a3e272107afb1b6bc3157520084d3d8ef786a3b155e284127d6be",
            "dc83b59caf23d74abfa33066f5ce17a122c3e3644043c8a4bcd5b00f9ce9b9d8"),
    MapTile(357, 5615, "2023", "5b44d7453ba7120561d3ffd4e7720e19b16528f54f95cd181ced325e5e519e38",
            "bce0b87920cb750ef7f0ed78da2ff401da4f7dc2b87e7e6946028a5f52504e7f"),
    MapTile(358, 5613, "2023", "da6c8ff8905af91b4779c3f2e613162d5e59d6316cf617162dfe72c56d92b874",
            "df6208afd8795f86b9b3518befb89f0415148239b1e063be8f21c6499ccdecb8"),
    MapTile(358, 5614, "2023", "27b8a445adbc94e8806b606ebbf937ac4d18b210bd919dacc55646cdbd77bba3",
            "de32d176610d6fcba04cdeecf02f89cb8c45eb009f28ee93c5c7c867394931ee"),
    MapTile(358, 5615, "2023", "af1969059bdd6367fef8244c9bd02788eb96ad02d4a2d8d0c4546c5358f2e5b5",
            "a56f156bcf8d545bf4b47be6ae3c9c892cfe828792762b0dcaa2aea5c9ad0f7a"),
    MapTile(359, 5613, "2023", "b7ac1045ec351b87d4537314721c0d8eb60ab3a248b39df68f4eb052bf0377ca",
            "7978c7e68fc0b06afdeda19506432aedffd4bc65afe6bafdfbbacc0b5e49e120"),
    MapTile(359, 5614, "2023", "67c4d22dcfa282d3a6b58e47fd57a0c9189b38f55c9c42bae4d9983aacebe643",
            "7e76f459bee41393904ffa77c8bbe64fa64354e7f1674d3b35d116e902d8dd6b"),
    MapTile(359, 5615, "2023", "c08ed9ea1fcd0fd7cbf30a7c74baab84ab7abbf847fe45d5dcc342a79276f973",
            "d168b7c89ec28af9f4c80d48cba86046ff0b409790ea50f32ba778918d1aae82"),
), FOREST_LONG_TERRAIN)
WATER_LONG = ForestCase("water_long_31s", "2022-02-23-11-45-35", 75100, 76650, 3,
                        (372900, 5609200, 374100, 5611200), (
    MapTile(372, 5609, "2023", "9446f3b9ea3c27d44251785e639a92f220ba70017af2af2e26d22206f47cac20",
            "01b0d6846a335b6f506b81835187298d4b5fbb505f5ad7ddaad4b049e2207c2e"),
    MapTile(372, 5610, "2023", "44ba9392570dd7c72302d1a5c5b809576db40d58984798be91ef355816e5352d",
            "9873ebc24a89cba69fb6b69b9588be875d0d527a7ce2ada1c4682420a802a3ed"),
    MapTile(372, 5611, "2023", "9a29277ebcacb7f17ee1d9260affb32fc4fd320fc57b2cf1df36c1a38e10e102",
            "3f57ee081317801d94b5c100cbee8228dbe73e44be7bdbbe41957ddb82f6a2d1"),
    MapTile(373, 5609, "2023", "26250bb652cd99120f66c8fe53767baa6c55ed96b90ba2cc1031931bef65c6f0",
            "afd3fcde7d627998e50d92e20409f94920b7635b80fa0f773fcddaba925abd37"),
    MapTile(373, 5610, "2023", "1238eb7f73ba5da24ecb21705db35a655d425a93984db94764a6562c42351879",
            "fbf97deba9cdda02a46324e1cb7220f8f618651f01f143306eedc8dbf949dbb4"),
    MapTile(373, 5611, "2023", "94aceb19e16262cc268845900b5c061a5b6547af26deae823a2989d7ed71edf8",
            "0f3672815953b38662c19aa5d76939064532fd8b6cfbdd9f2db9b80b8d2b6761"),
    MapTile(374, 5609, "2023", "d9620e919aecb5624827964a2e3d1c97c6093e1b5b55e6b771a787bf10a988cd",
            "469030a74f17c5b9785524ce40c8ee8331a7f1231f7f6e1771fe4e24e0669b54"),
    MapTile(374, 5610, "2023", "6cc71bcb7fb2118ea95c83d4d4ff0b2f5be840f6b57fffa465c6010c5668e375",
            "87b419b0ef31a60af59ccbbb287b08b60c5da2031a5cdc6d975696009d53487c"),
    MapTile(374, 5611, "2023", "b635fb07a2965c001df21c8cbe801c5a52595dba247cf07e806a47a5164fd173",
            "099c47104ecc937ca0acf1f031e6a018b7fa2d9d4154b7251420e490d2344fb2"),
), WATER)
SUBURB_LONG = ForestCase("suburb_long_31s", "2022-10-19-14-14-59", 176400, 177950, 13,
                         (363450, 5669450, 365050, 5671050), (
    MapTile(363, 5669, "2023", "79b193f48364780b8bb9e03a0aa49f42062879b74913a5373c4e56cc5999f85d",
            "e61a957f2cbd998d4be9c67f5ffdc57c2cc9eeca44722a55758383f21574149a"),
    MapTile(363, 5670, "2023", "a3d865f9a8f54fcb823caff72afb1d859abbf4a7ab9311f9f688696297525089",
            "dabc13a470a5194c2ddd12288675f4495cac48a2ef4a4e34f185acb70ed0736d"),
    MapTile(363, 5671, "2023", "eb7bb0acf5095bfced5a6730cbb139cd438c31b4de227ad5947c100a2b21efb5",
            "8b45b2a9410c586585680ddacf2ea412102ca18cd0b8a6bd4a2b11dff5e3ab36"),
    MapTile(364, 5669, "2023", "610d4a9af7127e3433f9143adbbcefce6d6cb813abecfaf9eff25087c1496c5b",
            "d231ea551e7d4945cda3c3aeb55e9a0925372bb4f91182096a409e9f9d0d566a"),
    MapTile(364, 5670, "2023", "33a3ff4f8b26a94ec9dc86969301be36f8f9b7b17409a6c6da4a230ed78c81f9",
            "9d71555c2a8aafad45a2414e30e30c8518388630b2e4edfe346fa25a7f4c6353"),
    MapTile(364, 5671, "2023", "449b6855acf17e2c25b3e237a59ed7294bcfeea24103543e87e9ee7e290790f4",
            "0b96d9c4f4d7062918bdd099319ed28f620ba0e323957366a5ba215a1441f0b9"),
    MapTile(365, 5669, "2023", "6e8c62113539da320cc91126da0c8f7bfa719028a925ac46cb9f00163e9d8d14",
            "4946e967a29fb3bae91cf8a655e88675ca86b30cde3c3b9cfa8c8cc1b7e0ba2b"),
    MapTile(365, 5670, "2023", "71f13441909278c4a3e902c345b0b9edc66f3eda2815749df1d3a92958c8fbe9",
            "8f8fd8485f9a3d5b3ba91acecbf4813e453dbedfdf97c637fe72f0c765bcf42e"),
    MapTile(365, 5671, "2023", "658370b44d5b3a147296f294f6846b73c4ccd7c1dbc8eafb3481efacfbbef62b",
            "1fefbd3130e0ba528f019c587ed363e036627297a32235de412e5b5af605e855"),
), SUBURB)
RANDOM_WATER = ForestCase("random-water01", "2022-02-23-11-45-35", 75100, 75750, 3,
                          (372850, 5609150, 374150, 5610550), (
    MapTile(372, 5609, "2023-03-02", "9446f3b9ea3c27d44251785e639a92f220ba70017af2af2e26d22206f47cac20",
            "01b0d6846a335b6f506b81835187298d4b5fbb505f5ad7ddaad4b049e2207c2e"),
    MapTile(372, 5610, "2023-03-02", "44ba9392570dd7c72302d1a5c5b809576db40d58984798be91ef355816e5352d",
            "9873ebc24a89cba69fb6b69b9588be875d0d527a7ce2ada1c4682420a802a3ed"),
    MapTile(373, 5609, "2023-03-02", "26250bb652cd99120f66c8fe53767baa6c55ed96b90ba2cc1031931bef65c6f0",
            "afd3fcde7d627998e50d92e20409f94920b7635b80fa0f773fcddaba925abd37"),
    MapTile(373, 5610, "2023-03-02", "1238eb7f73ba5da24ecb21705db35a655d425a93984db94764a6562c42351879",
            "fbf97deba9cdda02a46324e1cb7220f8f618651f01f143306eedc8dbf949dbb4"),
    MapTile(374, 5609, "2023-03-02", "d9620e919aecb5624827964a2e3d1c97c6093e1b5b55e6b771a787bf10a988cd",
            "469030a74f17c5b9785524ce40c8ee8331a7f1231f7f6e1771fe4e24e0669b54"),
    MapTile(374, 5610, "2023-03-02", "6cc71bcb7fb2118ea95c83d4d4ff0b2f5be840f6b57fffa465c6010c5668e375",
            "87b419b0ef31a60af59ccbbb287b08b60c5da2031a5cdc6d975696009d53487c"),
), WATER)
CASES = {case.name: case for case in (ORIGINAL, SUMMER, AUTUMN, SUBURB_CASE, URBAN_CASE, WATER_CASE,
                                      RANDOM_SUBURB, RANDOM_URBAN, RANDOM_WATER, SUBURB_LONG,
                                      FOREST_LONG, WATER_LONG)}
# Extended-duration validation cases. They intentionally overlap or extend the
# short frozen clips, so they are tracked as their own case group instead of
# polluting the initial terrain/random summaries.
LONG_CASE_NAMES = frozenset({"suburb_long_31s", "forest_long_31s", "water_long_31s"})


def case_for(record):
    """The original frozen artifacts predate the explicit case identifier."""
    name = record.get("case", ORIGINAL.name)
    if name not in CASES or record.get("campaign") != CASES[name].campaign:
        raise ValueError("Unknown or inconsistent LTC case")
    return CASES[name]
