import numpy as np

def precision_at_k(pred, gt, hist, mode="all", K=10):
    """
    Computes precision at K for evaluation.
    """
    precisions = []
    
    for uid in gt.keys():
        if uid not in pred:
            precisions.append(0.0)
            continue
            
        # Ground truth values as a set for O(1) lookup
        gt_items = set(gt[uid])
        # User history as a set
        hist_items = set(hist.get(uid, []))
        
        # Predicted items
        pred_items = pred[uid]
        
        filtered_preds = []
        for item in pred_items:
            # Based on mode:
            # "all": keep everything
            # "repurchase": only keep items the user has bought before
            # "new": only keep items the user has NEVER bought before
            if mode == "repurchase" and item not in hist_items: continue
            if mode == "new" and item in hist_items: continue
                
            filtered_preds.append(item)
            if len(filtered_preds) == K: break
                
        # If no items left after filtering, precision is 0
        if not filtered_preds:
            precisions.append(0.0)
            continue
            
        # Intersect with GT
        hits = len([x for x in filtered_preds if x in gt_items])
        precisions.append(hits / K)
        
    return np.mean(precisions) if precisions else 0.0

def precision_at_k_teacher(pred, gt, hist, filter_bought_items=True, K=10):
    """
    Calculates Precision@K ignoring history if `filter_bought_items=True`
    """
    precisions = []
    for uid in gt.keys():
        if uid not in pred:
            precisions.append(0.0)
            continue
            
        gt_items = set(gt[uid])
        
        # If filter_bought_items is True, we penalize evaluating items they already bought
        # by removing those from the top K predictions before evaluating performance against ground truth
        hist_items = set(hist.get(uid, [])) if filter_bought_items else set()
        
        pred_items = pred[uid]
        clean_preds = []
        for item in pred_items:
            if item not in hist_items:
                clean_preds.append(item)
            if len(clean_preds) == K:
                break
                
        hits = len([x for x in clean_preds if x in gt_items])
        precisions.append(hits / K)
        
    return np.mean(precisions) if precisions else 0.0
