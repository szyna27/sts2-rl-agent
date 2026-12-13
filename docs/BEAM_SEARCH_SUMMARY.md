# 1-turowy Beam Search oraz architektura hybrydowa (*Search + RL*) w *Slay the Spire 2*

Data: 2026-12-13  
Zakres: opis formalny 1-turowego *Beam Search*, przykład obliczeniowy krok po kroku, najważniejsze fragmenty implementacji i wykryte błędy, analiza wrażliwości szerokości wiązki (`w = 1, 4, 8, 10, 16`), porównanie pojedynczych walk (Akt 1 i Akt 3) oraz ewaluacja pełnych 3-aktowych runów w architekturze hybrydowej **Beam Search (walka) + MaskablePPO (metagra)**.

---

## 1. Opis algorytmu: 1-turowy *Beam Search*

### 1.1 Sformułowanie problemu optymalizacyjnego (jedna tura)
W każdej turze walki w *Slay the Spire 2* gracz dysponuje ograniczoną energią $E$ oraz ręką kart, które można zagrać w wielu kolejnościach. Kolejność zagrań wpływa na wynik tury (np. nałożenie efektu *Vulnerable* przed atakiem zwiększa jego obrażenia o 50%).

Dla stanu początkowego tury $s_0$, zbioru legalnych akcji $\mathcal{A}(s)$ (określonego przez maskę legalności silnika gry) oraz deterministycznego przejścia symulatora $s' = T(s, a)$ poszukujemy sekwencji akcji $\mathbf{a} = (a_1, a_2, \dots, a_k, a_{\text{end}})$ o długości $k \le D_{\max}$ maksymalizującej wartość stanu po zakończeniu tury gracza (wraz z atakami przeciwników):

$$\mathbf{a}^\star = \arg\max_{\mathbf{a}} \; F\big(T(s_0, \mathbf{a})\big)$$

### 1.2 Przebieg algorytmu i złożoność
Proste heurystyki (`attack_first`, `block_first`) oceniają tylko jedną kolejną akcję. Pełne przeszukiwanie drzewa wszystkich sekwencji ma złożoność wykładniczą $O(b^{D_{\max}})$. **Beam Search (przeszukiwanie wiązkowe)** ogranicza szerokość drzewa na każdym poziomie do $W$ (`beam_width`) najlepszych stanów:

1. Inicjalizujemy wiązkę stanem początkowym tury: $B_0 = \{s_0\}$.
2. Dla kolejnych poziomów głębokości $d = 0, \dots, D_{\max}-1$ (do wyczerpania budżetu rozwinięć $N_{\max}$):
   - Dla każdego stanu $s \in B_d$ pobieramy przyciętą listę legalnych akcji $\mathcal{A}_{\text{pruned}}(s)$ (pomijając identyczne kopie tej samej karty na ręce na ten sam cel).
   - Klonujemy stan walki (`clone_combat`) i wykonujemy akcję. Jeśli walka kończy się natychmiast (np. wygrana *lethal*), od razu oceniamy stan końcowy.
   - Równoważne stany pośrednie (ta sama sygnatura: HP, blok, energia, moce, wrogowie, ręka) łączymy (*transposition deduplication*), dzięki czemu równoważne permutacje (np. `Strike → Defend` i `Defend → Strike`) nie marnują slotów w wiązce.
   - Do następnego poziomu przechodzi wyłącznie $W$ najwyżej ocenionych stanów według oceny pośredniej $F_{\text{mid}}$:
     $$B_{d+1} = \operatorname{Top}_{W}\big(\operatorname{Exp}(B_d),\; F_{\text{mid}}\big)$$
3. Na stanach końcowych (brak dalszych ruchów, limit głębokości lub wczesne zakończenie tury) symulujemy rzeczywiste `end_player_turn()` na kopii stanu, wyznaczając dokładną ocenę końcową $F(s_{\text{after}})$.

Złożoność czasowa pojedynczego planowania tury jest ograniczona przez:

$$O\big(\min(D_{\max} \cdot W \cdot b,\; N_{\max})\big)$$

gdzie $b$ to średni współczynnik rozgałęzienia po przycinaniu, $W$ — szerokość wiązki, $D_{\max}$ — maksymalna głębokość, a $N_{\max}$ — twardy limit rozwinięć węzłów (`max_node_expansions`).

### 1.3 Funkcja oceny $F(s)$ i uzasadnienie wag
Dla stanów terminalnych (koniec walki) stosujemy priorytet leksykograficzny (metoda dużego $M$):

$$F(s) = \begin{cases} +100\,000 + 20 \cdot \text{HP}_{\text{gracza}} - c_{\text{pot}}\,n_{\text{pot}}, & \text{gdy wygrana}, \\ -100\,000 + \Delta\text{HP}_{\text{wrogów}} - c_{\text{pot}}\,n_{\text{pot}}, & \text{gdy porażka}. \end{cases}$$

Dla stanów nieterminalnych (walka trwa po zakończeniu tury):

$$F(s) = -w_{\text{hp}}\,\alpha(\text{HP})\,\Delta\text{HP}_{\text{gracza}}^{-} + 3{,}5\,\Delta\text{HP}_{\text{gracza}}^{+} + w_{\text{dmg}}\,\Delta\text{HP}_{\text{wrogów}} + w_{\text{kill}}\,n_{\text{zabitych}} + w_{\text{focus}}\,\text{Spread} + S_{\text{moce}} - w_{\text{junk}}\,\Delta n_{\text{śmieci}} - c_{\text{pot}}\,n_{\text{pot}}$$

gdzie $\alpha(\text{HP}) = 1 + 4 \cdot \max\big(0,\; 0{,}45 - \frac{\text{HP}}{\text{HP}_{\max}}\big)$ zwiększa wagę obrony przy niskim HP, $\text{Spread} = \max_i \text{HP}_i - \min_i \text{HP}_i$ premiuje skupianie ognia na jednym wrogu, a $S_{\text{moce}}$ ocenia przyrost skalujących mocy gracza (*Strength*, *Dexterity*, *Demon Form*, *Feel No Pain*, *Barricade* itp.) oraz debuffów na żywych wrogach (*Vulnerable*, *Weak*) ważonych ich HP.

**Dobór wag eksperckich** (istotne są ich względne proporcje, gdyż $\arg\max$ jest niezmienniczy na dodatnie skalowanie):
* $w_{\text{hp}} = 6{,}0$ vs $w_{\text{dmg}} = 2{,}5$ (stosunek ~2,4 : 1): HP gracza przechodzi między walkami przez cały run (leczenie jest rzadkie), więc oszczędzenie 1 HP jest cenniejsze niż zadanie 1 obrażenia wrogowi.
* $w_{\text{kill}} = 28{,}0$: eliminacja przeciwnika usuwa jego przyszłe ataki (~ekwiwalent uratowania ok. 5 HP).
* $w_{\text{vuln}} = 6{,}5$ (skalowane przez $\text{HP}_{\text{wroga}} / 50 \in [0{,}5;\; 1{,}8]$): debuff jest cenniejszy na bossie niż na słabym wrogu.
* $w_E = 0{,}4$ (tylko w ocenie pośredniej $F_{\text{mid}}$): mały tie-breaker, aby w trakcie tury nie odrzucać zbyt wcześnie stanów z niewydaną energią.

**Ocena pośrednia $F_{\text{mid}}(s)$ (`mid` = *mid-turn*, czyli „w środku tury”, przed wywołaniem `end_player_turn()`):**  
Używa dokładnie tego samego wzoru co $F(s)$, z dwiema różnicami:
1. ponieważ wróg jeszcze nie zaatakował, zamiast rzeczywistej utraty HP wstawiamy szacunek $\widehat{\Delta\text{HP}}_{\text{gracza}}^{-} = \max(0,\; \text{IncomingDamage} - \text{Block})$ (jeśli blok przekracza obrażenia, strata wynosi $0$, bo nie można „stracić ujemnego HP”),
2. do wyniku końcowego dodajemy małą premię za pozostałą w turze energię $+w_E \cdot E = +0{,}4 \cdot E$.

---

## 2. Przykład działania algorytmu krok po kroku (z dokładnymi obliczeniami)

### Dane wejściowe tury ($s_0$)
* **Gracz:** aktualne $\text{HP} = 80$, maksymalne $\text{HP}_{\max} = 80$, energia $E = 3$, blok $\text{Block} = 0$.
* **Ręka (3 karty):**
  1. **Bash** — koszt `2` energii, zadaje `8` obrażeń, nakłada efekt *Vulnerable* na `2` tury (przez ten czas kolejne ataki biją wroga o +50% mocniej).
  2. **Strike** — koszt `1` energii, zadaje `6` obrażeń.
  3. **Defend** — koszt `1` energii, daje `5` bloku (tarczy na tę turę).
* **Wróg (1 przeciwnik):** $\text{HP} = 16$, intencja w tej turze: **atak za `12` obrażeń**.
* **Szerokość wiązki w przykładzie:** $W = 2$. Startowa wiązka: $B_0 = \{s_0\}$.

### Co robi prosta heurystyka (`attack_first`)?
Heurystyka patrzy wyłącznie na stosunek `obrażenia / koszt`:
* `Strike`: $\frac{6}{1} = 6{,}0$ pkt za 1 energię *(wygrywa)*,
* `Bash`: $\frac{8}{2} = 4{,}0$ pkt za 1 energię.

Dlatego zagrywa `Strike → Bash`: wróg otrzymuje $6 + 8 = 14$ obrażeń, **przeżywa z `2 HP`** i w swojej turze zadaje graczowi `12` obrażeń.

---

### Krok 1: Poziom 1 — ocena pośrednia $F_{\text{mid}}$ („w środku tury”) i wyznaczenie wiązki $B_1$

W tym przykładzie (1 wróg, brak leczenia, brak śmieciowych kart, brak mikstur) wzór na ocenę pośrednią $F_{\text{mid}}$ upraszcza się do czterech składników:

$$F_{\text{mid}}(s) = \underbrace{-w_{\text{hp}} \cdot \alpha(\text{HP}) \cdot \widehat{\Delta\text{HP}}_{\text{gracza}}^{-}}_{\text{kara za szac. stratę HP}} + \underbrace{w_{\text{dmg}} \cdot \Delta\text{HP}_{\text{wrogów}}}_{\text{nagroda za obrażenia}} + \underbrace{S_{\text{moce}}}_{\text{moce i debuffy}} + \underbrace{w_E \cdot E}_{\text{pozostała energia}}$$

gdzie wagi z kodu wynoszą: $w_{\text{hp}} = 6{,}0$, $w_{\text{dmg}} = 2{,}5$, $w_E = 0{,}4$ oraz $w_{\text{vuln}} = 6{,}5$ (wchodząca do składnika $S_{\text{moce}} = w_{\text{vuln}} \cdot n_{\text{tur}} \cdot \text{skala HP}$).

Rozwijamy wszystkie 3 legalne pierwsze ruchy ze stanu $s_0$, czyli $\operatorname{Exp}(B_0) = \{s_A, s_B, s_C\}$:

#### Stan $s_A$: zagranie karty `Bash` (koszt `2`)
* **Zmiana stanu:** energia $E = 3 - 2 = 1$, blok $\text{Block} = 0$, wróg traci $\Delta\text{HP}_{\text{wrogów}} = 8$ (zostaje mu $16 - 8 = 8\text{ HP}$) i dostaje `2` tury *Vulnerable*.
* **Szacowana strata HP gracza:**
  $$\widehat{\Delta\text{HP}}_{\text{gracza}}^{-} = \max(0,\; 12 - \text{Block}) = \max(0,\; 12 - 0) = 12$$
* **Mnożnik niskiego HP $\alpha(\text{HP})$** (graczowi zostanie $80 - 12 = 68\text{ HP}$):
  $$\alpha(68) = 1 + 4 \cdot \max\left(0,\; 0{,}45 - \frac{68}{80}\right) = 1 + 4 \cdot \max(0,\; -0{,}40) = 1 + 0 = 1{,}0$$
* **Składnik za debuff *Vulnerable* ($S_{\text{moce}}$):**
  Najpierw liczymy skalę HP wroga (żeby debuff na słabym wrogu był wart mniej niż na bossie):
  $$\text{skala HP} = \min\left(1{,}8,\; \max\left(0{,}5,\; \frac{\text{HP}_{\text{wroga}}}{50}\right)\right) = \min\left(1{,}8,\; \max\left(0{,}5,\; \frac{8}{50}\right)\right) = \min(1{,}8,\; \max(0{,}5,\; 0{,}16)) = 0{,}5$$
  Następnie mnożymy wagę $w_{\text{vuln}} = 6{,}5$, liczbę tur efektu (`2`) i skalę HP (`0,5`):
  $$S_{\text{moce}} = 6{,}5 \cdot 2 \cdot 0{,}5 = +6{,}5$$
* **Podstawienie do $F_{\text{mid}}(s_A)$:**
  $$F_{\text{mid}}(s_A) = (-6{,}0 \cdot 1{,}0 \cdot 12) + (2{,}5 \cdot 8) + 6{,}5 + (0{,}4 \cdot 1) = -72 + 20 + 6{,}5 + 0{,}4 = \mathbf{-45{,}1}$$

#### Stan $s_B$: zagranie karty `Strike` (koszt `1`)
* **Zmiana stanu:** energia $E = 3 - 1 = 2$, blok $\text{Block} = 0$, wróg traci $\Delta\text{HP}_{\text{wrogów}} = 6$ (zostaje mu $10\text{ HP}$), brak debuffów ($S_{\text{moce}} = 0$).
* **Szacowana strata HP gracza:** $\widehat{\Delta\text{HP}}_{\text{gracza}}^{-} = \max(0,\; 12 - 0) = 12$, mnożnik $\alpha(68) = 1{,}0$.
* **Podstawienie do $F_{\text{mid}}(s_B)$:**
  $$F_{\text{mid}}(s_B) = (-6{,}0 \cdot 1{,}0 \cdot 12) + (2{,}5 \cdot 6) + 0 + (0{,}4 \cdot 2) = -72 + 15 + 0 + 0{,}8 = \mathbf{-56{,}2}$$

#### Stan $s_C$: zagranie karty `Defend` (koszt `1`)
* **Zmiana stanu:** energia $E = 3 - 1 = 2$, blok $\text{Block} = 5$, wróg traci $\Delta\text{HP}_{\text{wrogów}} = 0$ (nadal $16\text{ HP}$), brak debuffów ($S_{\text{moce}} = 0$).
* **Szacowana strata HP gracza:** $\widehat{\Delta\text{HP}}_{\text{gracza}}^{-} = \max(0,\; 12 - 5) = 7$ (graczowi zostanie $80 - 7 = 73\text{ HP}$, $\frac{73}{80} = 91{,}25\% \ge 45\% \Rightarrow \alpha(73) = 1{,}0$).
* **Podstawienie do $F_{\text{mid}}(s_C)$:**
  $$F_{\text{mid}}(s_C) = (-6{,}0 \cdot 1{,}0 \cdot 7) + (2{,}5 \cdot 0) + 0 + (0{,}4 \cdot 2) = -42 + 0 + 0 + 0{,}8 = \mathbf{-41{,}2}$$

#### Wyznaczenie nowej wiązki $B_1$ (cięcie do $W = 2$)
Ranking stanów po Poziomie 1: $s_C\;(-41{,}2) > s_A\;(-45{,}1) > s_B\;(-56{,}2)$.

$$B_1 = \operatorname{Top}_2\big(\{s_A, s_B, s_C\},\; F_{\text{mid}}\big) = \mathbf{\{s_C,\; s_A\}}$$

Stan $s_B$ (zaczynający od `Strike`) zostaje odcięty. Odrzucenie stanu nie usuwa żadnej karty z ręki — w $s_A$ i $s_C$ nadal można zagrać pozostałe karty (w tym `Strike` i `Defend`).

---

### Krok 2: Poziom 2 — rozwinięcie $B_1 = \{s_C, s_A\}$ i dokładna ocena końcowa $F(s)$

Dla zakończonej tury (po symulacji `end_player_turn()`) składnik $+0{,}4 \cdot E$ znika, a strata HP jest już dokładna.

#### 1. Sekwencja `Bash → Strike` (z $s_A$, koszt `2 + 1 = 3`)
* Wróg ma $8\text{ HP}$ i aktywne *Vulnerable*, więc `Strike` zadaje $6 \times 1{,}5 = 9$ obrażeń.
* $8 - 9 \le 0 \Rightarrow$ **wróg ginie natychmiast** (stan terminalny: wygrana, $\text{HP}_{\text{gracza}} = 80$, $n_{\text{pot}} = 0$).
* Wzór terminalny dla wygranej:
  $$F(s) = 100\,000 + 20 \cdot \text{HP}_{\text{gracza}} - 35 \cdot n_{\text{pot}}$$
* Podstawienie:
  $$F(\text{Bash} \to \text{Strike}) = 100\,000 + (20 \cdot 80) - 0 = 100\,000 + 1\,600 = \mathbf{+101\,600}$$

#### 2. Sekwencja `Bash → Defend` (z $s_A$; równoważna `Defend → Bash` z $s_C$ po deduplikacji)
* Zużyto całą energię ($E = 0$). Po `end_player_turn()` wróg ma $8\text{ HP}$ (przeżył, więc $n_{\text{zabitych}} = 0$), a jego efekt *Vulnerable* spada na końcu tury z `2` do `1` tury.
* Blok `5` pochłania część ciosu za `12`: rzeczywista strata HP gracza to $\Delta\text{HP}_{\text{gracza}}^{-} = 12 - 5 = 7$ ($\alpha = 1{,}0$).
* Składnik za *Vulnerable* (została `1` tura, $\text{skala HP} = 0{,}5$):
  $$S_{\text{moce}} = 6{,}5 \cdot 1 \cdot 0{,}5 = +3{,}25$$
* Podstawienie do głównego wzoru $F(s)$:
  $$F(\text{Bash} \to \text{Defend}) = (-6{,}0 \cdot 1{,}0 \cdot 7) + (2{,}5 \cdot 8) + 3{,}25 = -42 + 20 + 3{,}25 = \mathbf{-18{,}75}$$

#### 3. Sekwencja `Defend → Strike` (z $s_C$, koszt `1 + 1 = 2`, zostaje $E = 1$, brak kart za 1 energię)
* Wróg stracił $\Delta\text{HP}_{\text{wrogów}} = 6$, blok `5` obniżył obrażenia do $\Delta\text{HP}_{\text{gracza}}^{-} = 12 - 5 = 7$, brak debuffów ($S_{\text{moce}} = 0$):
  $$F(\text{Defend} \to \text{Strike}) = (-6{,}0 \cdot 1{,}0 \cdot 7) + (2{,}5 \cdot 6) + 0 = -42 + 15 = \mathbf{-27{,}0}$$

#### 4. Sekwencja pusta `end_turn` (zakończenie tury bez zagrywania kart)
* Wróg zadaje pełne `12` obrażeń, $\Delta\text{HP}_{\text{wrogów}} = 0$, $S_{\text{moce}} = 0$:
  $$F(\text{end\_turn}) = (-6{,}0 \cdot 1{,}0 \cdot 12) + 0 + 0 = \mathbf{-72{,}0}$$

#### *(Dla porównania)* Sekwencja heurystyki `Strike → Bash`
* Wróg stracił $6 + 8 = 14\text{ HP}$ (żyje z `2 HP`, została `1` tura *Vulnerable* $\Rightarrow S_{\text{moce}} = 6{,}5 \cdot 1 \cdot 0{,}5 = +3{,}25$), brak bloku $\Rightarrow \Delta\text{HP}_{\text{gracza}}^{-} = 12$:
  $$F(\text{Strike} \to \text{Bash}) = (-6{,}0 \cdot 1{,}0 \cdot 12) + (2{,}5 \cdot 14) + 3{,}25 = -72 + 35 + 3{,}25 = \mathbf{-33{,}75}$$

Ponieważ w pozostałych stanach nie ma już dalszych legalnych ruchów, $B_2 = \emptyset$ i przeszukiwanie kończy się.

---

### Krok 3: Wybór ostatecznej sekwencji $\mathbf{a}^\star$

Spośród wszystkich ocenionych sekwencji $\max$ wynosi $+101\,600$, natomiast $\arg\max$ zwraca **sekwencję akcji**, która tę największą wartość osiągnęła:

$$\mathbf{a}^\star = \arg\max_{\mathbf{a}}\; F\big(T(s_0, \mathbf{a})\big) = \mathbf{(\text{Bash},\; \text{Strike})}$$

*Beam Search* wykonuje w grze `Bash → Strike` i wygrywa walkę bez utraty HP.

---

## 3. Najważniejsze fragmenty kodu i naprawione błędy

### 3.1 Kluczowe fragmenty implementacji ([sts2_env/combat_search.py](file:///home/janek/MO_projekt/sts2-rl-agent/sts2_env/combat_search.py))

#### 1. Konfiguracja wag i budżetu przeszukiwania ([linie 78–107](file:///home/janek/MO_projekt/sts2-rl-agent/sts2_env/combat_search.py#L78-L107))
Wszystkie wagi funkcji oceny $F(s)$ oraz hiperparametry przeszukiwania są zebrane w dwóch klasach konfiguracyjnych:
```python
@dataclass(frozen=True)
class SearchEvalWeights:
    hp_loss_weight: float = 6.0
    low_hp_penalty_weight: float = 4.0
    enemy_hp_weight: float = 2.5
    kill_bonus: float = 28.0
    focus_fire_weight: float = 0.25
    status_curse_penalty: float = -4.0
    potion_use_penalty: float = -35.0
    remaining_energy_midturn_bonus: float = 0.4


@dataclass(frozen=True)
class SearchConfig:
    beam_width: int = 10
    max_depth: int = 8
    max_node_expansions: int = 120
    use_potions: bool = False
    evaluate_end_turn: bool = True
    weights: SearchEvalWeights = field(default_factory=SearchEvalWeights)
```

#### 2. Bezpieczne klonowanie stanu walki ([linie 211–249](file:///home/janek/MO_projekt/sts2-rl-agent/sts2_env/combat_search.py#L211-L249))
Głęboka kopia `CombatState` wraz z przepięciem domknięć funkcji ruchów potworów (z ochroną `seen_fns` przed cyklami rekurencyjnymi), dzięki czemu symulacja kandydatów nigdy nie modyfikuje prawdziwej walki:
```python
def clone_combat(combat: CombatState) -> CombatState:
    memo: dict[int, Any] = {}
    clone = copy.deepcopy(combat, memo)
    seen_fns: dict[int, Any] = {}

    if clone.pending_choice is not None and clone.pending_choice.resolver is not None:
        clone.pending_choice.resolver = _rebind_fn(
            clone.pending_choice.resolver, memo, seen_fns
        )

    for ai in clone.enemy_ais.values():
        for state in ai.states.values():
            if isinstance(state, MoveState):
                state.effect_fn = _rebind_fn(state.effect_fn, memo, seen_fns)
            ...
    return clone
```

#### 3. Funkcja oceny $F(s)$ oraz $F_{\text{mid}}(s)$ ([linie 364–445](file:///home/janek/MO_projekt/sts2-rl-agent/sts2_env/combat_search.py#L364-L445))
Priorytet wygranej/porażki ($\pm 100\,000$), rozróżnienie oceny po końcu tury od szacunku w trakcie tury (`is_post_end_turn`), mnożnik niskiego HP $\alpha(\text{HP})$ oraz suma składników:
```python
    if combat.is_over:
        if combat.player_won:
            return _WIN_SCORE + 20.0 * combat.player.current_hp + potion_cost
        ...
        return _LOSS_SCORE + enemy_dmg + potion_cost

    if is_post_end_turn:
        projected_hp = combat.player.current_hp
        hp_lost = max(0, -actual_hp_delta)
    else:
        incoming = incoming_attack_damage(combat)
        projected_unblocked = max(0, incoming - combat.player.block)
        projected_hp = combat.player.current_hp - projected_unblocked
        hp_lost = max(0, -actual_hp_delta) + projected_unblocked

    hp_ratio = max(0.0, projected_hp / baseline.player_max_hp)
    low_hp_multiplier = 1.0 + weights.low_hp_penalty_weight * max(0.0, 0.45 - hp_ratio)

    hp_term = -weights.hp_loss_weight * low_hp_multiplier * hp_lost + 3.5 * hp_healed
    enemy_term = (
        weights.enemy_hp_weight * total_enemy_hp_lost
        + weights.kill_bonus * enemies_killed
        + focus_bonus
    )
    power_term = _score_powers(combat, baseline, weights)
    midturn_energy = 0.0 if is_post_end_turn else weights.remaining_energy_midturn_bonus * combat.energy
    return hp_term + enemy_term + power_term + junk_term + potion_cost + midturn_energy
```

#### 4. Symulacja końca tury na liściach ([linie 534–564](file:///home/janek/MO_projekt/sts2-rl-agent/sts2_env/combat_search.py#L534-L564))
Na końcach gałęzi symulator wykonuje prawdziwe `end_player_turn()`, aby dokładnie policzyć obrażenia wrogów, bloki, relikty i moce:
```python
def _finalize_and_score(combat: CombatState, baseline: _CombatSnapshot, config: SearchConfig) -> float:
    leaf = clone_combat(combat)
    with preserve_instance_counter():
        ...
        if not leaf.is_over:
            leaf.end_player_turn()
    return evaluate_combat_state(leaf, baseline, config.weights, is_post_end_turn=True)
```

#### 5. Główna pętla *Beam Search* (`plan_turn`, [linie 622–720](file:///home/janek/MO_projekt/sts2-rl-agent/sts2_env/combat_search.py#L622-L720))
Rozwijanie przyciętych akcji, wyłapywanie natychmiastowych wygranych, deduplikacja równoważnych stanów (`_state_signature`) i cięcie wiązki do szerokości `W` (`ranked[: cfg.beam_width]`):
```python
    for _depth in range(cfg.max_depth):
        if not beam or nodes_expanded >= cfg.max_node_expansions:
            break
        next_candidates: dict[tuple[Any, ...], _SearchNode] = {}

        for node in beam:
            mask = get_action_mask(node.combat)
            actions = _pruned_legal_actions(node.combat, mask, use_potions=cfg.use_potions)
            for action in actions:
                child_combat = clone_combat(node.combat)
                with preserve_instance_counter():
                    ok = _apply_combat_action(child_combat, action)
                if not ok:
                    continue
                nodes_expanded += 1
                child_actions = node.actions + (action,)

                if child_combat.is_over or child_combat.round_number != combat.round_number:
                    score = evaluate_combat_state(child_combat, baseline, cfg.weights, is_post_end_turn=True)
                    if score > best_score:
                        best_score, best_actions = score, child_actions
                    continue

                sig = _state_signature(child_combat)
                mid_score = evaluate_combat_state(child_combat, baseline, cfg.weights, is_post_end_turn=False)
                if sig not in seen_signatures or mid_score > seen_signatures[sig]:
                    seen_signatures[sig] = mid_score
                    next_candidates[sig] = _SearchNode(child_combat, child_actions, mid_score)

        ranked = sorted(next_candidates.values(), key=lambda n: n.midturn_score, reverse=True)
        beam = ranked[: cfg.beam_width]  # B_{d+1} = Top_W(Exp(B_d), F_mid)
```

#### 6. Integracja z `MaskablePPO` (architektura hybrydowa, [sts2_env/metagame_env.py:50–115](file:///home/janek/MO_projekt/sts2-rl-agent/sts2_env/metagame_env.py#L50-L115))
Podpięcie *Beam Search* pod równoległy trening metagry (`SubprocVecEnv`, flaga `--combat-beam-search` w `train_metagame_ppo.py` i `evaluate_metagame_ppo.py`):
```python
    if spec.beam_search:
        from sts2_env.combat_search import SearchConfig, make_beam_search_combat_policy

        return make_beam_search_combat_policy(
            SearchConfig(
                beam_width=spec.beam_width,
                max_depth=spec.beam_max_depth,
                max_node_expansions=spec.beam_max_expansions,
                use_potions=spec.beam_use_potions,
            )
        )
```

### 3.2 Istotne błędy wykryte i naprawione w trakcie prac
* **Zawieszanie się heurystyk bazowych na `pending_choice`** ([sts2_env/heuristics.py:223–227](file:///home/janek/MO_projekt/sts2-rl-agent/sts2_env/heuristics.py#L223-L227)):
  Po zagraniu karty z obowiązkowym wyborem (np. *Armaments*, *Headbutt*) poprzedni kod zawsze zwracał `0` mimo `action_mask[0] == 0`, zawieszając walkę i sztucznie zaniżając wynik baseline'u (z `10–20%` do `0–3%` na mocnej talii). Po poprawce `Stalls = 0` we wszystkich testach:
  ```python
  # Przed poprawką:
  # if combat.pending_choice is not None:
  #     return 0

  # Po poprawce:
  if combat.pending_choice is not None:
      if len(action_mask) > 0 and action_mask[0]:
          return 0
      legal = np.flatnonzero(action_mask)
      return int(legal[0]) if len(legal) > 0 else 0
  ```
* **Rekurencyjne domknięcia w `clone_combat`** ([sts2_env/combat_search.py:141–209](file:///home/janek/MO_projekt/sts2-rl-agent/sts2_env/combat_search.py#L141-L209)):
  Część funkcji ruchów potworów w pełnych runach odwołuje się rekurencyjnie w swoim domknięciu, co powodowało `RecursionError`. Pre-alokacja slotów `CellType()` i rejestracja w `seen` przed rekurencją rozwiązały problem i zagwarantowały brak mutacji oryginalnej walki (pokryte testami w [tests/test_combat_search.py](file:///home/janek/MO_projekt/sts2-rl-agent/tests/test_combat_search.py)).
* **Korekta metryki `boss_reach` i nagród w metagrze (v2 → v3):**
  W starszej wersji v2 typ pokoju był odczytywany przed wykonaniem ruchu, co zaniżało `boss_reach` do 2% (realnie 55%) i psuło nagrody za elity/bossów. Środowisko v3 (oparte na `MaskablePPO`) rozwiązuje typ pokoju z wyniku ruchu.

---

## 4. Wyniki, wykresy i porównania

### 4.1 Dlaczego testowano różne szerokości wiązki (`w = 1, 4, 8, 10, 16`)?
Szerokość wiązki `w` steruje kompromisem między jakością decyzji a czasem obliczeń:
* w początkowym benchmarku pojedynczych walk (wykres 18) użyto domyślnego **`w = 10`** (pojedyncza walka trwa `< 1 s`),
* następnie przeprowadzono **analizę wrażliwości** dla `w ∈ {1, 4, 8, 16}` na 50 wspólnych walkach z bossami Aktu 1 (mocna 18-kartowa ulepszona talia + 4 relikty, bez mikstur; plik `models/beam_search_width_sweep.csv`),
* na jej podstawie wybrano **`w = 8`** jako punkt optymalny dla pojedynczych walk oraz **`w = 4`** (z limitem `60` rozwinięć) do wielogodzinnego/wieloepizodowego treningu `MaskablePPO` w pełnych runach, ponieważ daje **94% skuteczności przy ~2× krótszym czasie**.

| Szerokość wiązki (`W`) | Win% | 95% CI | Ceremonial Beast | The Kin | Vantom | Stracone HP | ms/walkę |
|---|---:|---|---:|---:|---:|---:|---:|
| `w = 1` *(greedy lookahead)* | 72.0% | [58.3%, 82.5%] | 85.7% (18/21) | 64.3% (9/14) | 60.0% (9/15) | 43.2 | 159.7 |
| **`w = 4`** *(kompromis pod trening PPO)* | **94.0%** | [83.8%, 97.9%] | 100.0% (21/21) | 92.9% (13/14) | 86.7% (13/15) | 28.9 | 434.6 |
| **`w = 8`** *(sweet spot / kolano Pareto)* | **98.0%** | [89.5%, 99.6%] | 100.0% (21/21) | 100.0% (14/14) | 93.3% (14/15) | 24.1 | 774.7 |
| `w = 16` *(diminishing returns)* | 98.0% | [89.5%, 99.6%] | 100.0% (21/21) | 100.0% (14/14) | 93.3% (14/15) | 22.7 | 1164.7 |

*(Dla porównania na tej samej mocnej talii: po naprawie buga `pending_choice` heurystyki osiągają `10.0%–20.0%` przy `55–57` straconego HP, a polityka PPO z wcześniejszego etapu osiągała `32.0%`, w tym `18%` na The Kin).*

![Analiza wrażliwości szerokości wiązki i krzywa Pareto](plots/17_beam_search_width_sensitivity.png)

### 4.2 Pojedyncze walki: Akt 1 i Akt 3 (`profile=full_run`, bez mikstur)
Źródła: `models/beam_search_act1_fullrun.csv` (`N=30/typ`, `Stalls=0`), `models/act1_fullrun_comparison.csv` (PPO, `N=100/typ`), `models/beam_search_act3_fullrun.csv` (`N=25/typ`, `Stalls=0`).

| Akt / Typ | Najlepsza heurystyka | Polityka PPO (`sparse_full`) | **`beam_search_w10`** | HP lost (`beam` vs heur.) |
|---|---:|---:|---:|---:|
| Akt 1 — Weak | 100.0% | 100.0% | **100.0%** | **0.1** vs 1.4–5.1 |
| Akt 1 — Normal | 100.0% | 100.0% | **100.0%** | **9.3** vs 19.0–21.8 |
| Akt 1 — Elite | 60.0% | 67.0% | **66.7%** | **40.0** vs 51.7–57.8 |
| Akt 1 — Boss | 3.3% | 9.0% | **50.0%** | **51.0** vs 59.6–60.1 |
| Akt 3 — Weak | 88.0% | 65–75%* | **96.0%** | **20.9** vs 31.9–36.4 |
| Akt 3 — Normal | 20.0% | ~20%* | **64.0%** | **39.8** vs 51.9–54.2 |
| Akt 3 — Elite | 0.0% | 0.0% | **8.0%** | 53.8 vs 55.0 |
| Akt 3 — Boss | 0.0% | 0.0% | **0.0%** | 47.4 vs 47.4 |

*\*Wyniki referencyjne PPO dla Aktu 3 pochodzą z ewaluacji na profilu `basic`.*

**Kluczowe obserwacje z wykresu 18:**
* W Akcie 1 na `Weak` i `Normal` wszystkie metody osiągają 100% wygranych, jednak *Beam Search* traci **ponad 2× mniej HP** (`9.3` vs `19.0–21.8`), co krytycznie wpływa na przeżywalność w pełnym runie.
* Na bossach Aktu 1 *Beam Search* osiąga **50%** wobec **3.3%** heurystyk i **9%** PPO, a w Akcie 3 Normal — **64%** wobec **20%**.
* Wynik **0%** na bossie Aktu 3 na wykresie 18 dotyczy wyłącznie **sztucznie losowanych talii z generatora** (`deck_builder`) — w pełnym runie, gdzie talię i relikty świadomie buduje `MaskablePPO`, ten sam *Beam Search* pokonuje bossa Aktu 3 i wygrywa całą grę.

![Porównanie pojedynczych walk: Akt 1 i Akt 3](plots/18_beam_search_combat_comparison.png)

### 4.3 Pełne 3-aktowe runy: architektura hybrydowa (*Beam Search + MaskablePPO*)
Do walk podpięto 1-turowy *Beam Search* (`w=4`, `max_expansions=60`, bez mikstur), a wszystkie decyzje metagry (mapa, wybór kart, relikty, sklep, ogniska, zdarzenia) wytrenowano algorytmem **MaskablePPO** (schemat v3, 1 019 650 parametrów, 12 równoległych środowisk, bez ręcznych heurystyk metagry).

* **Przebieg treningu (`models/metagame_ppo_beam_combat.csv`, 25 seedów eval):** wczesne zatrzymanie (`patience=6`) zakończyło trening po `24 000` kroków i przywróciło najlepszy checkpoint z kroku **`6 000`**: `mean_floor = 21.44`, `boss_reach = 96.0%` (24/25), `mean_return = +3.20` (dodatni zwrot!) oraz **`win_rate = 4.0%` (1/25 — pierwsza wygrana pełnego 3-aktowego runu w projekcie)**.
* **Niezależna ewaluacja sparowana na 50 wspólnych seedach (`20361112–20361161`, bez mikstur):**  
  Źródła: `models/metagame_eval_beam_combat.csv`, `models/metagame_eval_beam_combat_summary.csv` oraz wcześniejsze referencje PPO (`models/metagame_eval_sparse_combat_100.csv`, `models/metagame_sweep_holdout_100.csv`).

| Polityka | N | Wygrana runu | Akt 1 (`>16`) | Akt 2 (`>32`) | Boss reach | Śr. piętro | Max piętro | Śr. zwrot | Decyzje |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO walka + `random` *(ref.)* | 100 | 0.0% | 0.0% | 0.0% | 17.0% | 10.62 | — | −44.3 | — |
| PPO walka + Metagame PPO v3 *(ref.)* | 100 | 0.0% | 15.0% | 0.0% | 68.0% | 14.87 | ~32–36 | −31.5 | 34.4 |
| Beam Search (`w=4`) + `random` | 50 | 0.0% | 14.0% *(7/50)* | 0.0% *(0/50)* | 56.0% | 13.60 | 31 | −33.1 | 32.7 |
| **Beam Search (`w=4`) + MaskablePPO *(hybryda)*** | **50** | **2.0%** *(1/50)* | **42.0%** *(21/50)* | **6.0%** *(3/50)* | **92.0%** *(46/50)* | **19.56** | **45** | **−5.8** | **46.8** |

**Porównanie sparowane (`Beam Search + MaskablePPO` vs `Beam Search + random`, 50 wspólnych seedów):**
* bilans seed-po-seedzie: **32 wygrane / 13 remisów / 5 porażek**,
* średnia przewaga: **`+5.96` piętra**, 95% przedział ufności bootstrap: **`[+3.76, +8.62]`** (silna istotność statystyczna).

![Porównanie pełnych 3-aktowych runów: PPO vs hybryda Beam Search + MaskablePPO](plots/19_beam_search_full_run_comparison.png)

---

## 5. Wnioski i odtwarzalność

### Główne wnioski
1. **Synergia przeszukiwania i RL (hybryda *Search + RL*):** Ani samo czyste RL (`PPO + PPO v3`: `14.87` piętra, `0%` wygranych), ani sam *Beam Search* z losową metagrą (`13.60` piętra, `0%` wygranych) nie przechodziły Aktu 2. Dopiero ich połączenie dało **`19.56` piętra**, **`92%` dotarcia do bossa**, **`42%` ukończeń Aktu 1**, **`6%` ukończeń Aktu 2** oraz **pierwsze wygrane pełnych 3-aktowych runów** (`1/25` eval i `1/50` holdout).
2. **Wyjaśnienie ograniczeń wcześniejszego PPO w walce:** Wysoka skuteczność *Beam Search* na tych samych encounterach dowodzi, że bossowie są pokonywalni, a ograniczeniem wcześniejszej polityki walki PPO była uboga 217-wymiarowa obserwacja (`sts2_env/gym_env/observation.py`: brak bezwzględnego HP, skalarne ID karty, brak cech kart nie-atakujących).
3. **Kierunki dalszych prac:** Analiza wrażliwości wag funkcji oceny `SearchEvalWeights` (np. $w_{\text{hp}} / w_{\text{dmg}}$), dłuższy trening hybrydy z kontrolą KL, włączenie mikstur oraz integracja wyników do finalnego raportu PDF.

### Komendy do odtworzenia eksperymentów
```bash
# Testy jednostkowe i integracyjne (15 testów)
pytest tests/test_heuristics.py tests/test_combat_search.py

# Analiza wrażliwości szerokości wiązki (N=50)
python scripts/evaluate_combat_search.py --suite strong_deck_bosses --games 50 \
  --skip-heuristics --beam-widths 1 4 8 16 \
  --output models/beam_search_width_sweep.csv

# Pojedyncze walki: Akt 1 i Akt 3 (full_run, bez mikstur)
python scripts/evaluate_combat_search.py --suite act1_fullrun --games 30 \
  --output models/beam_search_act1_fullrun.csv
python scripts/evaluate_combat_search.py --suite act_all --act 3 --profile full_run --games 25 \
  --output models/beam_search_act3_fullrun.csv

# Trening hybrydy: MaskablePPO (metagra) + 1-turowy Beam Search (walka)
python -u scripts/train_metagame_ppo.py \
  --combat-beam-search --beam-width 4 --beam-max-expansions 60 \
  --total-steps 30000 --n-envs 12 --device cpu \
  --eval-every-steps 3000 --eval-episodes 25 --patience 6 --save-all-evals \
  --output models/metagame_ppo_beam_combat \
  --log-dir models/metagame_ppo_beam_combat_logs

# Niezależna ewaluacja sparowana na 50 wspólnych seedach: MaskablePPO vs random
python scripts/evaluate_metagame_ppo.py \
  --combat-beam-search --beam-width 4 --beam-max-expansions 60 \
  --model models/metagame_ppo_beam_combat.zip \
  --random-baseline --episodes 50 \
  --output models/metagame_eval_beam_combat.csv \
  --summary-output models/metagame_eval_beam_combat_summary.csv

# Wygenerowanie wykresów (docs/plots/17..19_*.png)
python scripts/plot_beam_search.py
```
