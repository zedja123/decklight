-- Test card: a Skill Card that gives its owner an Endless Deck (tests/engine/test_boss_battle_rules.py writes its
-- database). In the form of the real card of a Boss Battle Duel: one more card in the Main Deck, which leaves it before
-- the first hands and registers the rules.
--
-- The Main Deck is refilled to 40 and the Extra Deck to 15 whenever a card leaves, not during a chain; the new Main Deck
-- card is one missing from the starting list; at most 40 and 15 cards a turn; the owner draws until 5 cards, at least 1.
-- New cards go to a random place in the Deck, never the top or the bottom, without a shuffle: Deck position 16 of
-- third_party/patches/ygopro-core-deck-random.patch. An unpatched core shuffles the Deck instead.
local s,id=GetID()
function s.initial_effect(c)
	local e1=Effect.CreateEffect(c)
	e1:SetType(EFFECT_TYPE_FIELD+EFFECT_TYPE_CONTINUOUS)
	e1:SetProperty(EFFECT_FLAG_UNCOPYABLE+EFFECT_FLAG_CANNOT_DISABLE)
	e1:SetCode(EVENT_STARTUP)
	e1:SetRange(0x5f)
	e1:SetOperation(s.startup)
	c:RegisterEffect(e1)
end
local SEQ_DECKRANDOM=16
local MAIN_SIZE,EXTRA_SIZE,HAND_SIZE=40,15,5
local EXTRA_EXTENSION={5043010,16926971,21065189,21637210,64211118,68934651,30342076,59859086,78084378}

local BOSS,main_list,extra_list=nil,nil,nil
local added_main,added_extra,added_turn=0,0,-1

local function codes(location)
	local t={}
	for tc in Duel.GetFieldGroup(BOSS,location,0):Iter() do
		t[#t+1]=tc:GetOriginalCode()
	end
	table.sort(t) -- group order follows card ids, which the refills change
	return t
end

-- The entries of `list` that `have` lacks, as multisets.
local function missing(list,have)
	local n={}
	for _,code in ipairs(have) do n[code]=(n[code] or 0)+1 end
	local out={}
	for _,code in ipairs(list) do
		if (n[code] or 0)>0 then n[code]=n[code]-1 else out[#out+1]=code end
	end
	return out
end

local function create(list,count)
	local g=Group.CreateGroup()
	for i=1,count do
		-- a uniform pick, so a turn cap that stops the refill early does not favor low codes
		local k=Duel.GetRandomNumber(1,#list)
		g:AddCard(Duel.CreateToken(BOSS,table.remove(list,k)))
	end
	return g
end

local function snapshot()
	main_list=codes(LOCATION_DECK|LOCATION_HAND)
	extra_list=codes(LOCATION_EXTRA)
	for _,code in ipairs(EXTRA_EXTENSION) do extra_list[#extra_list+1]=code end
end

local function room(location,size,added)
	return math.min(size-Duel.GetFieldGroupCount(BOSS,location,0),size-added)
end

local function refill()
	if Duel.GetTurnCount()~=added_turn then
		added_main,added_extra,added_turn=0,0,Duel.GetTurnCount()
	end
	local n=room(LOCATION_DECK,MAIN_SIZE,added_main)
	if n>0 then
		local list=missing(main_list,codes(LOCATION_DECK))
		n=math.min(n,#list)
		if n>0 then
			added_main=added_main+n
			Duel.SendtoDeck(create(list,n),BOSS,SEQ_DECKRANDOM,REASON_RULE)
		end
	end
	n=room(LOCATION_EXTRA,EXTRA_SIZE,added_extra)
	if n>0 then
		local list=missing(extra_list,codes(LOCATION_EXTRA))
		n=math.min(n,#list)
		if n>0 then
			added_extra=added_extra+n
			Duel.SendtoDeck(create(list,n),BOSS,SEQ_DECKTOP,REASON_RULE)
		end
	end
end

function s.startup(e,tp,eg,ep,ev,re,r,rp)
	aux.SetSkillOp(2)(e,tp,eg,ep,ev,re,r,rp)
	BOSS=tp
	snapshot()
	local e2=Effect.GlobalEffect()
	e2:SetType(EFFECT_TYPE_FIELD+EFFECT_TYPE_CONTINUOUS)
	e2:SetCode(EVENT_ADJUST)
	e2:SetCondition(function() return Duel.GetCurrentChain()==0 and Duel.GetTurnCount()>0
		and (room(LOCATION_DECK,MAIN_SIZE,0)>0 or room(LOCATION_EXTRA,EXTRA_SIZE,0)>0) end)
	e2:SetOperation(refill)
	Duel.RegisterEffect(e2,BOSS)

	local e3=Effect.GlobalEffect()
	e3:SetType(EFFECT_TYPE_FIELD)
	e3:SetProperty(EFFECT_FLAG_PLAYER_TARGET)
	e3:SetCode(EFFECT_DRAW_COUNT)
	e3:SetTargetRange(1,0)
	e3:SetValue(function() return math.max(1,HAND_SIZE-Duel.GetFieldGroupCount(BOSS,LOCATION_HAND,0)) end)
	Duel.RegisterEffect(e3,BOSS)
end
